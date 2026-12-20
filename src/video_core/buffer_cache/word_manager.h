// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <bit>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "common/alignment.h"
#include "common/common_funcs.h"
#include "common/common_types.h"
#include "common/div_ceil.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/nx2_direct.h"
#include "video_core/nx2_inval_skip.h"

namespace VideoCommon {

constexpr u64 PAGES_PER_WORD = 64;
constexpr u64 BYTES_PER_PAGE = Core::DEVICE_PAGESIZE;
constexpr u64 BYTES_PER_WORD = PAGES_PER_WORD * BYTES_PER_PAGE;

/// CPU state of the pages a range touches.
struct CpuPageCoverage {
    bool any_modified;  ///< Some page is CPU modified
    bool all_modified;  ///< Every page is CPU modified
    bool any_untracked; ///< Some page is write-unprotected (only exact when none is modified)
};

enum class Type {
    CPU,
    GPU,
    CachedCPU,
    Untracked,
    Preflushable,
    /// EDEN_NX2_COH_R1: the page owes a repair (a recorded constant) before a GPU consumer uses
    /// the buffer copy. OR-ed into the CPU dirty queries (IsRegionModified(CPU), the sync-fast
    /// and coverage primitives' any-modified) so every consumer that would skip a sync syncs;
    /// never an upload range (ForEachModifiedRange(CPU) does not read it).
    Coh,
    Max
};

template <class DeviceTracker, size_t stack_words, size_t size_bytes>
struct WordManager {
    static constexpr size_t num_words = Common::DivCeil(size_bytes, BYTES_PER_WORD);

    explicit WordManager(VAddr cpu_addr_, DeviceTracker& tracker_) : tracker{&tracker_}, cpu_addr{cpu_addr_} {
        std::fill_n(heap.data() + size_t(Type::CPU) * num_words, num_words, ~u64{0});
        std::fill_n(heap.data() + size_t(Type::Untracked) * num_words, num_words, ~u64{0});
        // Clean up tailing bits
        u64 const last_word_size = size_bytes % BYTES_PER_WORD;
        u64 const last_local_page = Common::DivCeil(last_word_size, BYTES_PER_PAGE);
        u64 const shift = (PAGES_PER_WORD - last_local_page) % PAGES_PER_WORD;
        u64 const last_word = (~u64{0} << shift) >> shift;
        heap[num_words * size_t(Type::CPU) + num_words - 1] = last_word;
        heap[num_words * size_t(Type::Untracked) + num_words - 1] = last_word;
    }
    explicit WordManager() = default;

    static u64 ExtractBits(u64 word, size_t page_start, size_t page_end) {
        constexpr size_t number_bits = sizeof(u64) * 8;
        const size_t limit_page_end = number_bits - (std::min)(page_end, number_bits);
        u64 bits = (word >> page_start) << page_start;
        bits = (bits << limit_page_end) >> limit_page_end;
        return bits;
    }

    static std::pair<size_t, size_t> GetWordPage(VAddr address) {
        const size_t converted_address = size_t(address);
        const size_t word_number = converted_address / BYTES_PER_WORD;
        const size_t amount_pages = converted_address % BYTES_PER_WORD;
        return std::make_pair(word_number, amount_pages / BYTES_PER_PAGE);
    }

    template <typename Func>
    void IterateWords(size_t offset, size_t size, Func&& func) const {
        using FuncReturn = std::invoke_result_t<Func, std::size_t, u64>;
        const size_t start = size_t(std::max<s64>(s64(offset), 0LL));
        const size_t end = size_t(std::max<s64>(s64(offset + size), 0LL));
        if (!(start >= size_bytes || end <= start)) {
            auto [start_word, start_page] = GetWordPage(start);
            auto [end_word, end_page] = GetWordPage(end + BYTES_PER_PAGE - 1ULL);
            start_word = (std::min)(start_word, num_words);
            end_word = (std::min)(end_word, num_words);
            const size_t diff = end_word - start_word;
            end_word += (end_page + PAGES_PER_WORD - 1ULL) / PAGES_PER_WORD;
            end_word = (std::min)(end_word, num_words);
            end_page += diff * PAGES_PER_WORD;
            constexpr u64 base_mask{~0ULL};
            for (size_t word_index = start_word; word_index < end_word; word_index++) {
                const u64 mask = ExtractBits(base_mask, start_page, end_page);
                start_page = 0;
                end_page -= PAGES_PER_WORD;
                if constexpr (std::is_same_v<FuncReturn, bool>) { // bool return
                    if (func(word_index, mask))
                        return;
                } else {
                    func(word_index, mask);
                }
            }
        }
    }

    template <typename Func>
    void IteratePages(u64 mask, Func&& func) const {
        size_t offset = 0;
        while (mask != 0) {
            const size_t empty_bits = std::countr_zero(mask);
            offset += empty_bits;
            mask = mask >> empty_bits;

            const size_t continuous_bits = std::countr_one(mask);
            func(offset, continuous_bits);
            mask = continuous_bits < PAGES_PER_WORD ? (mask >> continuous_bits) : 0;
            offset += continuous_bits;
        }
    }

    /// @brief Change the state of a range of pages
    /// @param type          Type of the page
    /// @param enable        If enabling or disabling
    /// @param dirty_addr    Base address to mark or unmark as modified
    /// @param size          Size in bytes to mark or unmark as modified
    void ChangeRegionState(Type type, bool enable, u64 dirty_addr, u64 size) noexcept {
        std::span<u64> state_words = Span(type);
        [[maybe_unused]] std::span<u64> untracked_words = Span(Type::Untracked);
        [[maybe_unused]] std::span<u64> cached_words = Span(Type::CachedCPU);
        std::vector<std::pair<VAddr, u64>> ranges;
        IterateWords(dirty_addr - cpu_addr, size, [&](size_t index, u64 mask) {
            if (!enable && (type == Type::CPU || type == Type::CachedCPU)) {
                // Direct pages stay CPU modified and untracked: never write-protected for the
                // buffer cache, and its copies of them are always re-read from guest memory.
                mask &= ~DirectWord(index);
            }
            if (type == Type::CPU || type == Type::CachedCPU) {
                CollectChangedRanges(!enable, index, untracked_words[index], mask, ranges);
            }
            if (enable) {
                state_words[index] |= mask;
                if (type == Type::CPU || type == Type::CachedCPU)
                    untracked_words[index] |= mask;
                if (type == Type::CPU)
                    cached_words[index] &= ~mask;
            } else {
                if (type == Type::CPU || type == Type::CachedCPU)
                    InvalSkip::NoteTrackerClear(std::popcount(state_words[index] & mask));
                if (type == Type::CPU)
                    cached_words[index] &= ~(state_words[index] & mask);
                state_words[index] &= ~mask;
                if (type == Type::CPU || type == Type::CachedCPU)
                    untracked_words[index] &= ~mask;
            }
            if (type == Type::CPU || type == Type::CachedCPU) {
                PublishNoOp(index, mask);
            }
        });
        if (!ranges.empty()) {
            ApplyCollectedRanges(ranges, (!enable) ? 1 : -1);
        }
    }

    /// @brief Loop over each page in the given range.
    /// Turn off those bits and notify the tracker if needed. Call the given function on each turned off range.
    /// @param type            Type of the address
    /// @param clear           Whetever to clear
    /// @param query_cpu_range Base CPU address to loop over
    /// @param size            Size in bytes of the CPU range to loop over
    /// @param func            Function to call for each turned off region
    template <typename Func>
    void ForEachModifiedRange(Type type, bool clear, VAddr query_cpu_range, s64 size, Func&& func) {
        //static_assert(type != Type::Untracked);
        std::span<u64> state_words = Span(type);
        std::span<u64> untracked_words = Span(Type::Untracked);
        std::span<u64> cached_words = Span(Type::CachedCPU);
        size_t const offset = query_cpu_range - cpu_addr;
        bool pending = false;
        size_t pending_offset{};
        size_t pending_pointer{};
        const auto release = [&]() {
            func(cpu_addr + pending_offset * BYTES_PER_PAGE,
                 (pending_pointer - pending_offset) * BYTES_PER_PAGE);
        };
        std::vector<std::pair<VAddr, u64>> ranges;
        // Sync fast bit 1: a word with nothing modified in the range (and, clearing CPU state,
        // nothing untracked) is left as it is: its pass reports nothing, collects no range and
        // clears no bit. EDEN_NX2_SYNC_FAST=verify: the pass runs and must change nothing.
        const bool skip_clean = !Nx2Perf::sync_fast_verify;
        const bool verify_clean = Nx2Perf::sync_fast_verify;
        const bool cpu_type = type == Type::CPU || type == Type::CachedCPU;
        bool verify_failed = false;
        u64 verify_checks = 0;
        // legacycost: pages tracked again by this pass, CPU-modified / untracked only.
        u64 rearm_dirty = 0;
        u64 rearm_clean = 0;
        IterateWords(offset, size, [&](size_t index, u64 mask) {
            if (type == Type::GPU)
                mask &= ~untracked_words[index];
            const u64 word = state_words[index] & mask;
            const bool clean =
                word == 0 && (!clear || !cpu_type || (untracked_words[index] & mask) == 0);
            if (clean && skip_clean) {
                return;
            }
            if (clear) {
                const bool check = clean && verify_clean;
                const u64 state_before = check ? state_words[index] : 0;
                const u64 untracked_before = check ? untracked_words[index] : 0;
                const u64 cached_before = check ? cached_words[index] : 0;
                const size_t ranges_before = ranges.size();
                // Direct pages are reported, never cleared (see ChangeRegionState).
                const u64 clear_mask = type == Type::CPU || type == Type::CachedCPU
                                           ? mask & ~DirectWord(index)
                                           : mask;
                if (type == Type::CPU || type == Type::CachedCPU) {
                    CollectChangedRanges(true, index, untracked_words[index], clear_mask, ranges);
                    InvalSkip::NoteTrackerClear(std::popcount(state_words[index] & clear_mask));
                    if (Nx2Perf::enabled) {
                        const u64 rearm = untracked_words[index] & clear_mask;
                        rearm_dirty += static_cast<u64>(std::popcount(rearm & word));
                        rearm_clean += static_cast<u64>(std::popcount(rearm & ~word));
                    }
                }
                state_words[index] &= ~clear_mask;
                if (type == Type::CPU || type == Type::CachedCPU)
                    untracked_words[index] &= ~clear_mask;
                if (type == Type::CPU)
                    cached_words[index] &= ~(word & clear_mask);
                if (type == Type::CPU || type == Type::CachedCPU)
                    PublishNoOp(index, clear_mask);
                if (check) [[unlikely]] {
                    ++verify_checks;
                    verify_failed |= state_words[index] != state_before ||
                                     untracked_words[index] != untracked_before ||
                                     cached_words[index] != cached_before ||
                                     ranges.size() != ranges_before;
                }
            }
            const size_t base_offset = index * PAGES_PER_WORD;
            IteratePages(word, [&](size_t pages_offset, size_t pages_size) {
                if (!pending) {
                    pending_offset = base_offset + pages_offset;
                    pending_pointer = base_offset + pages_offset + pages_size;
                    pending = true;
                } else if (pending_pointer == base_offset + pages_offset) {
                    pending_pointer += pages_size;
                } else {
                    func(cpu_addr + pending_offset * BYTES_PER_PAGE, (pending_pointer - pending_offset) * BYTES_PER_PAGE);
                    pending_offset = base_offset + pages_offset;
                    pending_pointer = base_offset + pages_offset + pages_size;
                }
            });
        });
        if (pending) {
            release();
        }
        if (!ranges.empty()) {
            ApplyCollectedRanges(ranges, 1);
        }
        if ((rearm_dirty | rearm_clean) != 0) {
            Nx2Perf::Add(Nx2Perf::Counter::LcRearmDirty, rearm_dirty);
            Nx2Perf::Add(Nx2Perf::Counter::LcRearmClean, rearm_clean);
        }
        if (verify_checks != 0) [[unlikely]] {
            Nx2Perf::Add(Nx2Perf::Counter::SyncFastCheckWord, verify_checks);
        }
        if (verify_failed) [[unlikely]] {
            Nx2Perf::SyncFastVerifyFail(Nx2Perf::Counter::SyncFastVerifyWord,
                                        "clean word changed by its pass", query_cpu_range,
                                        static_cast<u64>(size));
        }
    }

    /// @brief Returns true when a region has been modified
    /// @param type   Type of region
    /// @param offset Offset in bytes from the start of the buffer
    /// @param size   Size in bytes of the region to query for modifications
    [[nodiscard]] bool IsRegionModified(Type type, u64 offset, u64 size) const noexcept {
        //static_assert(type != Type::Untracked);
        const std::span<const u64> state_words = Span(type);
        const std::span<const u64> untracked_words = Span(Type::Untracked);
        const std::span<const u64> coh_words = Span(Type::Coh);
        // (CPU: a page owing a repair counts as one to sync; GPU: as one whose newest bytes are
        // not in guest memory, which consumers reading guest memory then leave to the buffer
        // path. A mask, not a branch: PGO)
        const u64 coh_on =
            u64{0} - (static_cast<u64>(type == Type::CPU) | static_cast<u64>(type == Type::GPU));
        bool result = false;
        IterateWords(offset, size, [&](size_t index, u64 mask) {
            if (type == Type::GPU)
                mask &= ~untracked_words[index];
            return ((state_words[index] | (coh_words[index] & coh_on)) & mask) != 0 ? (result = true)
                                                                                    : false;
        });
        return result;
    }

    /// EDEN_NX2_COH_R1: sets (or clears) the coherence word over the pages of a region; returns
    /// how many pages changed.
    u64 ChangeCoh(u64 offset, u64 size, bool set) noexcept {
        const std::span<u64> coh_words = Span(Type::Coh);
        u64 changed = 0;
        IterateWords(offset, size, [&](size_t index, u64 mask) {
            const u64 before = coh_words[index];
            coh_words[index] = set ? before | mask : before & ~mask;
            changed += static_cast<u64>(std::popcount(before ^ coh_words[index]));
            return false;
        });
        return changed;
    }

    /// EDEN_NX2_COH_R1: whether a page of the region owes a repair.
    [[nodiscard]] bool AnyCoh(u64 offset, u64 size) const noexcept {
        const std::span<const u64> coh_words = Span(Type::Coh);
        bool result = false;
        IterateWords(offset, size, [&](size_t index, u64 mask) {
            result = (coh_words[index] & mask) != 0;
            return result;
        });
        return result;
    }

    /// Whether every page of the region is of `type` (stops at the first that is not).
    [[nodiscard]] bool IsRegionAll(Type type, u64 offset, u64 size) const noexcept {
        const std::span<const u64> state_words = Span(type);
        bool all = true;
        IterateWords(offset, size, [&](size_t index, u64 mask) {
            all = (state_words[index] & mask) == mask;
            return !all;
        });
        return all;
    }

    /// EDEN_NX2_SYNC_FAST bit 2: whether a page of the region is CPU modified or untracked
    /// (stops at the first such word).
    [[nodiscard]] bool AnyCpuModifiedOrUntracked(u64 offset, u64 size) const noexcept {
        const std::span<const u64> cpu_words = Span(Type::CPU);
        const std::span<const u64> untracked_words = Span(Type::Untracked);
        const std::span<const u64> coh_words = Span(Type::Coh);
        bool result = false;
        IterateWords(offset, size, [&](size_t index, u64 mask) {
            result = ((cpu_words[index] | untracked_words[index] | coh_words[index]) & mask) != 0;
            return result;
        });
        return result;
    }

    /// EDEN_NX2_INVAL_SKIP: whether every page of the region is CPU modified, untracked and not
    /// cached-CPU (marking it CPU modified changes no word and notifies nothing).
    [[nodiscard]] bool AllCpuModifiedUntracked(u64 offset, u64 size) const noexcept {
        const std::span<const u64> cpu_words = Span(Type::CPU);
        const std::span<const u64> untracked_words = Span(Type::Untracked);
        const std::span<const u64> cached_words = Span(Type::CachedCPU);
        bool all = true;
        IterateWords(offset, size, [&](size_t index, u64 mask) {
            all = (cpu_words[index] & mask) == mask && (untracked_words[index] & mask) == mask &&
                  (cached_words[index] & mask) == 0;
            return !all;
        });
        return all;
    }

    /// AllCpuModifiedUntracked for the pages `mask` of word `index`.
    [[nodiscard]] bool AllCpuModifiedUntrackedWord(size_t index, u64 mask) const noexcept {
        return (Span(Type::CPU)[index] & mask) == mask &&
               (Span(Type::Untracked)[index] & mask) == mask &&
               (Span(Type::CachedCPU)[index] & mask) == 0;
    }

    /// EDEN_NX2_INVAL_SKIP=verify: appends the CPU, untracked and cached-CPU bits of each page
    /// of the region (bits 0, 1, 2).
    void AppendCpuState(u64 offset, u64 size, std::vector<u8>& out) const {
        const std::span<const u64> cpu_words = Span(Type::CPU);
        const std::span<const u64> untracked_words = Span(Type::Untracked);
        const std::span<const u64> cached_words = Span(Type::CachedCPU);
        IterateWords(offset, size, [&](size_t index, u64 mask) {
            for (; mask != 0; mask &= mask - 1) {
                const int bit = std::countr_zero(mask);
                out.push_back(static_cast<u8>(((cpu_words[index] >> bit) & 1) |
                                              (((untracked_words[index] >> bit) & 1) << 1) |
                                              (((cached_words[index] >> bit) & 1) << 2)));
            }
        });
    }

    /// @brief Accumulates the CPU state of the pages a region touches into `result`. Returns true
    /// once some but not all pages are known to be modified (nothing else matters then).
    bool AccumulateCpuCoverage(u64 offset, u64 size, CpuPageCoverage& result) const noexcept {
        const std::span<const u64> cpu_words = Span(Type::CPU);
        const std::span<const u64> untracked_words = Span(Type::Untracked);
        const std::span<const u64> coh_words = Span(Type::Coh);
        IterateWords(offset, size, [&](size_t index, u64 mask) {
            const u64 word = cpu_words[index] & mask;
            // A page owing a repair is one to sync, never one guest memory is authoritative for
            // (all_modified: CPU only, so a read-only shadow of guest memory is refused there)
            result.any_modified |= ((cpu_words[index] | coh_words[index]) & mask) != 0;
            result.all_modified &= word == mask;
            result.any_untracked |= (untracked_words[index] & mask) != 0;
            return result.any_modified && !result.all_modified;
        });
        return result.any_modified && !result.all_modified;
    }

    /// @brief Returns a begin end pair with the inclusive modified region
    /// @param offset Offset in bytes from the start of the buffer
    /// @param size   Size in bytes of the region to query for modifications
    [[nodiscard]] std::pair<u64, u64> ModifiedRegion(Type type, u64 offset, u64 size) const noexcept {
        //static_assert(type != Type::Untracked);
        const std::span<const u64> state_words = Span(type);
        const std::span<const u64> untracked_words = Span(Type::Untracked);
        u64 begin = (std::numeric_limits<u64>::max)(), end = 0;
        IterateWords(offset, size, [&](size_t index, u64 mask) {
            if (type == Type::GPU)
                mask &= ~untracked_words[index];
            const u64 word = state_words[index] & mask;
            if (word != 0) {
                const u64 local_page_begin = std::countr_zero(word);
                const u64 local_page_end = PAGES_PER_WORD - std::countl_zero(word);
                const u64 page_index = index * PAGES_PER_WORD;
                begin = (std::min)(begin, page_index + local_page_begin);
                end = page_index + local_page_end;
            }
        });
        return begin < end ? std::make_pair<u64, u64>(begin * BYTES_PER_PAGE, end * BYTES_PER_PAGE)
            : std::make_pair<u64, u64>(0, 0);
    }

    void FlushCachedWrites() noexcept {
        auto const cached_words = Span(Type::CachedCPU);
        auto const untracked_words = Span(Type::Untracked);
        auto const cpu_words = Span(Type::CPU);
        std::vector<std::pair<VAddr, u64>> ranges;
        for (u64 word_index = 0; word_index < num_words; ++word_index) {
            const u64 cached_bits = cached_words[word_index];
            CollectChangedRanges(false, word_index, untracked_words[word_index], cached_bits, ranges);
            untracked_words[word_index] |= cached_bits;
            cpu_words[word_index] |= cached_bits;
            cached_words[word_index] = 0;
            PublishNoOp(word_index, cached_bits);
        }
        if (!ranges.empty()) {
            ApplyCollectedRanges(ranges, -1);
        }
    }

    /// @brief Notify tracker about changes in the CPU tracking state of a word in the buffer
    /// @param add_to_tracker If add to tracker (selects changed bits)
    /// @param word_index     Index to the word to notify to the tracker
    /// @param current_bits   Current state of the word
    /// @param new_bits       New state of the word
    /// @tparam add_to_tracker True when the tracker should start tracking the new pages
    void CollectChangedRanges(bool add_to_tracker, u64 word_index, u64 current_bits, u64 new_bits, std::vector<std::pair<VAddr, u64>>& out_ranges) const {
        u64 changed_bits = (add_to_tracker ? current_bits : ~current_bits) & new_bits;
        VAddr addr = cpu_addr + word_index * BYTES_PER_WORD;
        IteratePages(changed_bits, [&](size_t offset, size_t size) {
            out_ranges.emplace_back(addr + offset * BYTES_PER_PAGE, size * BYTES_PER_PAGE);
        });
    }

    void ApplyCollectedRanges(std::vector<std::pair<VAddr, u64>>& ranges, int delta) const {
        if (ranges.empty())
            return;
        std::sort(ranges.begin(), ranges.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        // Coalesce adjacent/contiguous ranges
        std::vector<std::pair<VAddr, size_t>> coalesced;
        coalesced.reserve(ranges.size());
        VAddr cur_addr = ranges[0].first;
        size_t cur_size = static_cast<size_t>(ranges[0].second);
        for (size_t i = 1; i < ranges.size(); ++i) {
            if (cur_addr + cur_size == ranges[i].first) {
                cur_size += static_cast<size_t>(ranges[i].second);
            } else {
                coalesced.emplace_back(cur_addr, cur_size);
                cur_addr = ranges[i].first;
                cur_size = static_cast<size_t>(ranges[i].second);
            }
        }
        coalesced.emplace_back(cur_addr, cur_size);
        InvalSkip::t_tracker_notifications += coalesced.size();
        // Use batch API to reduce lock acquisitions and contention.
        tracker->UpdatePagesCachedBatch(coalesced, delta);
        ranges.clear();
    }

    /// @brief Notify tracker about changes in the CPU tracking state of a word in the buffer
    /// @param add_to_tracker True when the tracker should start tracking the new pages
    /// @param word_index   Index to the word to notify to the tracker
    /// @param current_bits Current state of the word
    /// @param new_bits     New state of the word
    void NotifyRasterizer(bool add_to_tracker, u64 word_index, u64 current_bits, u64 new_bits) const {
        u64 changed_bits = (add_to_tracker ? current_bits : ~current_bits) & new_bits;
        VAddr addr = cpu_addr + word_index * BYTES_PER_WORD;
        IteratePages(changed_bits, [&](size_t offset, size_t size) {
            ++InvalSkip::t_tracker_notifications;
            tracker->UpdatePagesCachedCount(addr + offset * BYTES_PER_PAGE, size * BYTES_PER_PAGE, add_to_tracker ? 1 : -1);
        });
    }

    /// Invalidation skip: publishes for the pages `mask` of word `index` whether marking them
    /// CPU modified would change them (InvalSkip::TrackerBit: not CPU modified, not untracked or
    /// cached-CPU). After every change of their CPU, untracked or cached-CPU bits.
    void PublishNoOp(size_t index, u64 mask) const noexcept {
        if (mask == 0) {
            return;
        }
        const std::span<const u64> cpu_words = Span(Type::CPU);
        const std::span<const u64> untracked_words = Span(Type::Untracked);
        const std::span<const u64> cached_words = Span(Type::CachedCPU);
        const u64 noop = cpu_words[index] & untracked_words[index] & ~cached_words[index];
        InvalSkip::PublishTracker(cpu_addr / BYTES_PER_PAGE + index * PAGES_PER_WORD, mask, noop);
    }

    /// Direct pages (VideoCommon::Nx2Direct::Pages) of this manager's word `index`.
    [[nodiscard]] u64 DirectWord(size_t index) const noexcept {
        return Nx2Direct::Pages::Word(cpu_addr / BYTES_PER_WORD + index);
    }

    std::span<u64> Span(Type type) noexcept {
        return std::span<u64>(heap.data() + num_words * size_t(type), num_words);
    }

    std::span<const u64> Span(Type type) const noexcept {
        return std::span<const u64>(heap.data() + num_words * size_t(type), num_words);
    }

    std::array<u64, size_t(Type::Max) * num_words> heap = {};
    DeviceTracker* tracker = nullptr;
    VAddr cpu_addr = 0;
};

} // namespace VideoCommon
