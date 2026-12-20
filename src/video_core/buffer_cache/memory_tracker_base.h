// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <bit>
#include <deque>
#include <limits>
#include <type_traits>
#include "common/container/unordered_set.h"
#include <utility>

#include "common/alignment.h"
#include "common/common_types.h"
#include "video_core/buffer_cache/word_manager.h"

namespace VideoCommon {

template <typename DeviceTracker>
class MemoryTrackerBase {
    static constexpr size_t MAX_CPU_PAGE_BITS = 36; // device addresses (MaxwellDeviceTraits)
    static constexpr size_t HIGHER_PAGE_BITS = 22;
    static constexpr size_t HIGHER_PAGE_SIZE = 1ULL << HIGHER_PAGE_BITS;
    static constexpr size_t HIGHER_PAGE_MASK = HIGHER_PAGE_SIZE - 1ULL;
    static constexpr size_t NUM_HIGH_PAGES = 1ULL << (MAX_CPU_PAGE_BITS - HIGHER_PAGE_BITS);
    static constexpr size_t MANAGER_POOL_SIZE = 32;
    static constexpr size_t WORDS_STACK_NEEDED = HIGHER_PAGE_SIZE / BYTES_PER_WORD;
    using Manager = WordManager<DeviceTracker, WORDS_STACK_NEEDED, HIGHER_PAGE_SIZE>;

public:
    MemoryTrackerBase(DeviceTracker& device_tracker_) : device_tracker{&device_tracker_} {}
    ~MemoryTrackerBase() = default;

    /// Returns the inclusive CPU modified range in a begin end pair
    [[nodiscard]] std::pair<u64, u64> ModifiedCpuRegion(VAddr query_cpu_addr, u64 query_size) noexcept {
        return IteratePairs<true>(query_cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            return manager->ModifiedRegion(Type::CPU, offset, size);
        });
    }

    /// Returns the inclusive GPU modified range in a begin end pair
    [[nodiscard]] std::pair<u64, u64> ModifiedGpuRegion(VAddr query_cpu_addr, u64 query_size) noexcept {
        return IteratePairs<false>(query_cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            return manager->ModifiedRegion(Type::GPU, offset, size);
        });
    }

    /// Returns true if a region has been modified from the CPU
    [[nodiscard]] bool IsRegionCpuModified(VAddr query_cpu_addr, u64 query_size) noexcept {
        return IteratePages<true>(query_cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            return manager->IsRegionModified(Type::CPU, offset, size);
        });
    }

    /// IsRegionCpuModified without creating tracker regions (inspection only): a region not
    /// created yet counts as modified, as a new one starts.
    [[nodiscard]] bool IsRegionCpuModifiedNoCreate(VAddr query_cpu_addr, u64 query_size) noexcept {
        if (query_size == 0) {
            return false;
        }
        const size_t last = (query_cpu_addr + query_size - 1) >> HIGHER_PAGE_BITS;
        for (size_t page = query_cpu_addr >> HIGHER_PAGE_BITS; page <= last; ++page) {
            if (top_tier[page] == nullptr) {
                return true;
            }
        }
        return IteratePages<false>(query_cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            return manager->IsRegionModified(Type::CPU, offset, size);
        });
    }

    /// CPU state of the pages of a region in one pass (stops once it is partially modified).
    /// Nothing modified and nothing untracked means ForEachUploadRange would change nothing.
    [[nodiscard]] CpuPageCoverage CpuCoverage(VAddr query_cpu_addr, u64 query_size) noexcept {
        CpuPageCoverage result{.any_modified = false, .all_modified = true, .any_untracked = false};
        IteratePages<true>(query_cpu_addr, query_size, [&result](Manager* manager, u64 offset, size_t size) {
            return manager->AccumulateCpuCoverage(offset, size, result);
        });
        return result;
    }

    /// EDEN_NX2_SYNC_FAST bit 2: whether CpuCoverage would find a CPU-modified or untracked page
    /// (as it, regions are created where missing); stops at the first one.
    [[nodiscard]] bool IsRegionCpuModifiedOrUntracked(VAddr query_cpu_addr, u64 query_size) noexcept {
        return IteratePages<true>(query_cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            return manager->AnyCpuModifiedOrUntracked(offset, size);
        });
    }

    /// EDEN_NX2_INVAL_SKIP: whether MarkRegionAsCpuModified would change nothing: every page CPU
    /// modified, untracked and not cached-CPU. A region not created yet counts as such (a new
    /// one starts so), and none is created here.
    [[nodiscard]] bool IsRegionCpuModifiedUntrackedNoCreate(VAddr query_cpu_addr,
                                                           u64 query_size) noexcept {
        // Most ranges sit in one word of one region (64 pages): tested directly.
        const u64 query_end = query_cpu_addr + query_size;
        if (query_size != 0 && (query_cpu_addr >> HIGHER_PAGE_BITS) ==
                                   ((query_end - 1) >> HIGHER_PAGE_BITS)) {
            const u64 offset = query_cpu_addr & HIGHER_PAGE_MASK;
            const u64 first = offset / BYTES_PER_PAGE;
            const u64 last = (offset + query_size - 1) / BYTES_PER_PAGE;
            if (first / PAGES_PER_WORD == last / PAGES_PER_WORD) {
                const Manager* const manager = top_tier[query_cpu_addr >> HIGHER_PAGE_BITS];
                if (manager == nullptr) {
                    return true;
                }
                const u64 low = first % PAGES_PER_WORD;
                const u64 high = last % PAGES_PER_WORD;
                const u64 mask = (~u64{0} >> (63 - high)) & (~u64{0} << low);
                return manager->AllCpuModifiedUntrackedWord(first / PAGES_PER_WORD, mask);
            }
        }
        return !IteratePages<false>(query_cpu_addr, query_size,
                                    [](Manager* manager, u64 offset, size_t size) {
                                        return !manager->AllCpuModifiedUntracked(offset, size);
                                    });
    }

    /// EDEN_NX2_INVAL_SKIP=verify: the CPU state bits of each page of a region
    /// (WordManager::AppendCpuState; a region not created yet as a new one starts: 0b011).
    void CpuStateSnapshot(VAddr query_cpu_addr, u64 query_size, std::vector<u8>& out) const {
        out.clear();
        if (query_size == 0) {
            return;
        }
        const u64 end = query_cpu_addr + query_size;
        for (u64 high = query_cpu_addr >> HIGHER_PAGE_BITS; high <= (end - 1) >> HIGHER_PAGE_BITS;
             ++high) {
            const u64 base = high << HIGHER_PAGE_BITS;
            const u64 begin = (std::max)(query_cpu_addr, base);
            const u64 stop = (std::min)(end, base + HIGHER_PAGE_SIZE);
            if (const Manager* const manager = top_tier[high]) {
                manager->AppendCpuState(begin - base, stop - begin, out);
            } else {
                const u64 pages = (stop - 1) / BYTES_PER_PAGE - begin / BYTES_PER_PAGE + 1;
                out.insert(out.end(), pages, u8{3});
            }
        }
    }

    /// Returns true if a region has been modified from the GPU
    [[nodiscard]] bool IsRegionGpuModified(VAddr query_cpu_addr, u64 query_size) noexcept {
        return IteratePages<false>(query_cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            return manager->IsRegionModified(Type::GPU, offset, size);
        });
    }

    /// Returns true if a region has been marked as Preflushable
    [[nodiscard]] bool IsRegionPreflushable(VAddr query_cpu_addr, u64 query_size) noexcept {
        return IteratePages<false>(query_cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            return manager->IsRegionModified(Type::Preflushable, offset, size);
        });
    }

    /// Whether every page of a region is Preflushable (a region not created yet is not)
    [[nodiscard]] bool IsRegionAllPreflushable(VAddr query_cpu_addr, u64 query_size) noexcept {
        if (query_size == 0) {
            return false;
        }
        const size_t last = (query_cpu_addr + query_size - 1) >> HIGHER_PAGE_BITS;
        for (size_t page = query_cpu_addr >> HIGHER_PAGE_BITS; page <= last; ++page) {
            if (top_tier[page] == nullptr) {
                return false;
            }
        }
        return !IteratePages<false>(query_cpu_addr, query_size,
                                    [](Manager* manager, u64 offset, size_t size) {
                                        return !manager->IsRegionAll(Type::Preflushable, offset,
                                                                     size);
                                    });
    }

    /// Mark region as CPU modified, notifying the device_tracker about this change
    void MarkRegionAsCpuModified(VAddr dirty_cpu_addr, u64 query_size) {
        IteratePages<true>(dirty_cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            manager->ChangeRegionState(Type::CPU, true, manager->cpu_addr + offset, size);
        });
    }

    /// EDEN_NX2_COH_R1: sets (or clears) the coherence word over a region (regions are created
    /// when setting); returns how many pages changed.
    u64 ChangeRegionCoh(VAddr cpu_addr, u64 query_size, bool set) {
        u64 changed = 0;
        if (set) {
            IteratePages<true>(cpu_addr, query_size, [&changed](Manager* manager, u64 offset, size_t size) {
                changed += manager->ChangeCoh(offset, size, true);
            });
        } else {
            IteratePages<false>(cpu_addr, query_size, [&changed](Manager* manager, u64 offset, size_t size) {
                changed += manager->ChangeCoh(offset, size, false);
            });
        }
        return changed;
    }

    /// EDEN_NX2_COH_R1: whether a page of a region owes a repair (no region is created).
    [[nodiscard]] bool IsRegionCoh(VAddr cpu_addr, u64 query_size) noexcept {
        return IteratePages<false>(cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            return manager->AnyCoh(offset, size);
        });
    }

    /// Unmark region as CPU modified, notifying the device_tracker about this change
    void UnmarkRegionAsCpuModified(VAddr dirty_cpu_addr, u64 query_size) {
        IteratePages<true>(dirty_cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            manager->ChangeRegionState(Type::CPU, false, manager->cpu_addr + offset, size);
        });
    }

    /// Mark region as modified from the host GPU
    void MarkRegionAsGpuModified(VAddr dirty_cpu_addr, u64 query_size) noexcept {
        IteratePages<true>(dirty_cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            manager->ChangeRegionState(Type::GPU, true, manager->cpu_addr + offset, size);
        });
    }

    /// Mark region as modified from the host GPU
    void MarkRegionAsPreflushable(VAddr dirty_cpu_addr, u64 query_size) noexcept {
        IteratePages<true>(dirty_cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            manager->ChangeRegionState(Type::Preflushable, true, manager->cpu_addr + offset, size);
        });
    }

    /// Unmark region as modified from the host GPU
    void UnmarkRegionAsGpuModified(VAddr dirty_cpu_addr, u64 query_size) noexcept {
        IteratePages<true>(dirty_cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            manager->ChangeRegionState(Type::GPU, false, manager->cpu_addr + offset, size);
        });
    }

    /// Unmark region as modified from the host GPU
    void UnmarkRegionAsPreflushable(VAddr dirty_cpu_addr, u64 query_size) noexcept {
        IteratePages<true>(dirty_cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            manager->ChangeRegionState(Type::Preflushable, false, manager->cpu_addr + offset, size);
        });
    }

    /// Mark region as modified from the CPU
    /// but don't mark it as modified until FlusHCachedWrites is called.
    void CachedCpuWrite(VAddr dirty_cpu_addr, u64 query_size) {
        IteratePages<true>(dirty_cpu_addr, query_size, [this](Manager* manager, u64 offset, size_t size) {
            const VAddr cpu_address = manager->cpu_addr + offset;
            manager->ChangeRegionState(Type::CachedCPU, true, cpu_address, size);
            cached_pages.insert(u32(cpu_address >> HIGHER_PAGE_BITS));
        });
    }

    /// Flushes cached CPU writes, and notify the device_tracker about the deltas
    void FlushCachedWrites(VAddr query_cpu_addr, u64 query_size) noexcept {
        IteratePages<false>(query_cpu_addr, query_size, [](Manager* manager, [[maybe_unused]] u64 offset, [[maybe_unused]] size_t size) {
            manager->FlushCachedWrites();
        });
    }

    void FlushCachedWrites() noexcept {
        for (auto id : cached_pages) {
            top_tier[id]->FlushCachedWrites();
        }
        cached_pages.clear();
    }

    /// Call 'func' for each CPU modified range and unmark those pages as CPU modified
    template <typename Func>
    void ForEachUploadRange(VAddr query_cpu_range, u64 query_size, Func&& func) {
        IteratePages<true>(query_cpu_range, query_size, [&func](Manager* manager, u64 offset, size_t size) {
            manager->ForEachModifiedRange(Type::CPU, true, manager->cpu_addr + offset, size, func);
        });
    }

    /// Call 'func' for each GPU modified range and unmark those pages as GPU modified
    template <typename Func>
    void ForEachDownloadRange(VAddr query_cpu_range, u64 query_size, bool clear, Func&& func) {
        IteratePages<false>(query_cpu_range, query_size, [&func, clear](Manager* manager, u64 offset, size_t size) {
            manager->ForEachModifiedRange(Type::GPU, clear, manager->cpu_addr + offset, size, func);
        });
    }

    /// Call 'func' for each Preflushable range (whole pages), clearing nothing
    template <typename Func>
    void ForEachPreflushableRange(VAddr query_cpu_range, u64 query_size, Func&& func) {
        IteratePages<false>(query_cpu_range, query_size, [&func](Manager* manager, u64 offset, size_t size) {
            manager->ForEachModifiedRange(Type::Preflushable, false, manager->cpu_addr + offset, size, func);
        });
    }

    template <typename Func>
    void ForEachDownloadRangeAndClear(VAddr query_cpu_range, u64 query_size, Func&& func) {
        IteratePages<false>(query_cpu_range, query_size, [&func](Manager* manager, u64 offset, size_t size) {
            manager->ForEachModifiedRange(Type::GPU, true, manager->cpu_addr + offset, size, func);
        });
    }

private:
    template <bool create_region_on_fail, typename Func>
    bool IteratePages(VAddr cpu_address, size_t size, Func&& func) {
        using FuncReturn = typename std::invoke_result<Func, Manager*, u64, size_t>::type;
        static constexpr bool BOOL_BREAK = std::is_same_v<FuncReturn, bool>;
        std::size_t remaining_size{size};
        std::size_t page_index{cpu_address >> HIGHER_PAGE_BITS};
        u64 page_offset{cpu_address & HIGHER_PAGE_MASK};
        while (remaining_size > 0) {
            const std::size_t copy_amount{
                std::min<std::size_t>(HIGHER_PAGE_SIZE - page_offset, remaining_size)};
            auto* manager{top_tier[page_index]};
            if (manager) {
                if constexpr (BOOL_BREAK) {
                    if (func(manager, page_offset, copy_amount)) {
                        return true;
                    }
                } else {
                    func(manager, page_offset, copy_amount);
                }
            } else if constexpr (create_region_on_fail) {
                CreateRegion(page_index);
                manager = top_tier[page_index];
                if constexpr (BOOL_BREAK) {
                    if (func(manager, page_offset, copy_amount)) {
                        return true;
                    }
                } else {
                    func(manager, page_offset, copy_amount);
                }
            }
            page_index++;
            page_offset = 0;
            remaining_size -= copy_amount;
        }
        return false;
    }

    template <bool create_region_on_fail, typename Func>
    std::pair<u64, u64> IteratePairs(VAddr cpu_address, size_t size, Func&& func) {
        std::size_t remaining_size{size};
        std::size_t page_index{cpu_address >> HIGHER_PAGE_BITS};
        u64 page_offset{cpu_address & HIGHER_PAGE_MASK};
        u64 begin = (std::numeric_limits<u64>::max)();
        u64 end = 0;
        while (remaining_size > 0) {
            const std::size_t copy_amount{
                std::min<std::size_t>(HIGHER_PAGE_SIZE - page_offset, remaining_size)};
            auto* manager{top_tier[page_index]};
            const auto execute = [&] {
                auto [new_begin, new_end] = func(manager, page_offset, copy_amount);
                if (new_begin != 0 || new_end != 0) {
                    const u64 base_address = page_index << HIGHER_PAGE_BITS;
                    begin = (std::min)(new_begin + base_address, begin);
                    end = (std::max)(new_end + base_address, end);
                }
            };
            if (manager) {
                execute();
            } else if constexpr (create_region_on_fail) {
                CreateRegion(page_index);
                manager = top_tier[page_index];
                execute();
            }
            page_index++;
            page_offset = 0;
            remaining_size -= copy_amount;
        }
        if (begin < end) {
            return std::make_pair(begin, end);
        } else {
            return std::make_pair(0ULL, 0ULL);
        }
    }

    void CreateRegion(std::size_t page_index) {
        const VAddr base_cpu_addr = page_index << HIGHER_PAGE_BITS;
        top_tier[page_index] = GetNewManager(base_cpu_addr);
    }

    Manager* GetNewManager(VAddr base_cpu_address) {
        if (free_managers.empty()) {
            manager_pool.emplace_back();
            auto& last_pool = manager_pool.back();
            for (size_t i = 0; i < MANAGER_POOL_SIZE; i++) {
                new (&last_pool[i]) Manager(0, *device_tracker);
                free_managers.push_back(&last_pool[i]);
            }
        }
        Manager* new_manager = free_managers.front();
        new_manager->cpu_addr = base_cpu_address;
        free_managers.pop_front();
        return new_manager;
    }

    std::array<Manager*, NUM_HIGH_PAGES> top_tier{};
    std::deque<std::array<Manager, MANAGER_POOL_SIZE>> manager_pool;
    std::deque<Manager*> free_managers;
    ::Common::unordered_set<u32> cached_pages;
    DeviceTracker* device_tracker = nullptr;
};

} // namespace VideoCommon
