// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <optional>
#include <vector>

#include <boost/container/small_vector.hpp>

#include "common/common_types.h"
#include "common/container/unordered_map.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2_perf_counters.h"

namespace VideoCommon {

struct VirtualSegment {
    GPUVAddr gpu_addr;
    DAddr device_addr;
    u32 size;
};

using VirtualSegments = boost::container::small_vector<VirtualSegment, 8>;

class VirtualRangeCache {
public:
    static constexpr size_t MAX_ENTRIES = 8192;
    static constexpr size_t MAX_DEFERRED = 4096;

    /// Drops the entries the unmaps since the last call overlap (Query does it first; callers
    /// that skip Query call it, else the queue overflows and every entry goes).
    void ApplyPendingUnmaps() {
        if (has_deferred.load(std::memory_order_acquire)) {
            ApplyDeferred();
        }
    }

    /// `compute`: the binding's pipeline kind (perf counters only). The answer is valid until
    /// the next Query (a prefix answer lives in one buffer).
    const VirtualSegments* Query(Tegra::MemoryManager& memory, GPUVAddr gpu_addr, u32 size,
                                 bool compute = false) {
        ApplyPendingUnmaps();
        if (entries.size() > MAX_ENTRIES) {
            Nx2Perf::Add(Nx2Perf::Counter::VrcInvalidated, entries.size());
            entries.clear();
        }
        const size_t as_id = memory.GetID();
        const u64 key = MakeKey(as_id, gpu_addr);
        const auto it = entries.find(key);
        const bool known =
            it != entries.end() && it->second.as_id == as_id && it->second.gpu_addr == gpu_addr;
        if (known && it->second.size == size) {
            Nx2Perf::Add(Nx2Perf::Counter::VrcHit);
            return &it->second.segments;
        }
        // Bindings at one address change size (a window into a pool): the walk of a prefix of a
        // range walked and fully mapped splits where that walk did, so its segments, the last
        // cut, are the prefix's (the unmaps that drop the entry cover the prefix too).
        if (known && it->second.size > size && !it->second.segments.empty()) {
            const GPUVAddr end = gpu_addr + size;
            prefix.clear();
            for (const VirtualSegment& segment : it->second.segments) {
                if (segment.gpu_addr >= end) {
                    break;
                }
                prefix.push_back(segment);
                prefix.back().size =
                    static_cast<u32>((std::min<u64>)(segment.size, end - segment.gpu_addr));
            }
            Nx2Perf::Add(Nx2Perf::Counter::VrcHitPrefix);
            return &prefix;
        }
        if (Nx2Perf::enabled) {
            Nx2Perf::Add(known ? Nx2Perf::Counter::VrcMissSize : Nx2Perf::Counter::VrcMissNew);
            Nx2Perf::Add(compute ? Nx2Perf::Counter::VrcWalksCompute
                                 : Nx2Perf::Counter::VrcWalksGfx);
            Nx2Perf::Add(Nx2Perf::Counter::VrcPagesWalked,
                         ((gpu_addr + size - 1) >> 12) - (gpu_addr >> 12) + 1);
        }
        Entry entry{};
        entry.as_id = as_id;
        entry.gpu_addr = gpu_addr;
        entry.size = size;
        const auto ranges = memory.GetSubmappedRange(gpu_addr, size);
        GPUVAddr expected = gpu_addr;
        bool contiguous = true;
        for (const auto& [range_addr, range_size] : ranges) {
            if (range_addr != expected || range_size == 0) {
                contiguous = false;
                break;
            }
            const std::optional<DAddr> device_addr = memory.GpuToCpuAddress(range_addr);
            if (!device_addr || *device_addr == 0) {
                contiguous = false;
                break;
            }
            if (range_size > static_cast<size_t>((std::numeric_limits<u32>::max)())) {
                contiguous = false;
                break;
            }
            entry.segments.push_back(VirtualSegment{
                .gpu_addr = range_addr,
                .device_addr = *device_addr,
                .size = static_cast<u32>(range_size),
            });
            expected += range_size;
        }
        if (!contiguous || expected != gpu_addr + size) {
            entry.segments.clear();
        }
        const auto result = entries.insert_or_assign(key, std::move(entry));
        return &result.first->second.segments;
    }

    void Unmap(size_t as_id, GPUVAddr gpu_addr, u64 size) {
        if (size == 0) {
            return;
        }
        {
            std::scoped_lock lock{deferred_mutex};
            if (!deferred.empty()) {
                DeferredUnmap& last = deferred.back();
                if (last.as_id == as_id && last.gpu_addr + last.size == gpu_addr) {
                    last.size += size;
                    has_deferred.store(true, std::memory_order_release);
                    return;
                }
            }
            if (deferred.size() >= MAX_DEFERRED) {
                deferred.clear();
                deferred_overflow = true;
            } else {
                deferred.push_back(DeferredUnmap{
                    .as_id = as_id,
                    .gpu_addr = gpu_addr,
                    .size = size,
                });
            }
        }
        has_deferred.store(true, std::memory_order_release);
    }

private:
    struct Entry {
        VirtualSegments segments;
        size_t as_id{};
        GPUVAddr gpu_addr{};
        u32 size{};
    };

    struct DeferredUnmap {
        size_t as_id;
        GPUVAddr gpu_addr;
        u64 size;
    };

    static u64 MakeKey(size_t as_id, GPUVAddr gpu_addr) {
        return (static_cast<u64>(as_id) << 48) ^ gpu_addr;
    }

    void ApplyDeferred() {
        std::vector<DeferredUnmap> pending;
        bool overflow = false;
        {
            std::scoped_lock lock{deferred_mutex};
            has_deferred.store(false, std::memory_order_release);
            pending.swap(deferred);
            overflow = deferred_overflow;
            deferred_overflow = false;
        }
        if (overflow) {
            Nx2Perf::Add(Nx2Perf::Counter::VrcInvalidated, entries.size());
            entries.clear();
            return;
        }
        if (pending.empty() || entries.empty()) {
            return;
        }
        for (auto it = entries.begin(); it != entries.end();) {
            const Entry& entry = it->second;
            const GPUVAddr entry_end = entry.gpu_addr + entry.size;
            bool overlaps = false;
            for (const DeferredUnmap& unmap : pending) {
                if (unmap.as_id != entry.as_id) {
                    continue;
                }
                if (entry.gpu_addr < unmap.gpu_addr + unmap.size && unmap.gpu_addr < entry_end) {
                    overlaps = true;
                    break;
                }
            }
            if (overlaps) {
                Nx2Perf::Add(Nx2Perf::Counter::VrcInvalidated);
                it = entries.erase(it);
            } else {
                ++it;
            }
        }
    }

    ::Common::unordered_map<u64, Entry> entries;
    VirtualSegments prefix; ///< Query's answer for a prefix of an entry
    std::vector<DeferredUnmap> deferred;
    std::mutex deferred_mutex;
    std::atomic<bool> has_deferred{false};
    bool deferred_overflow{};
};

} // namespace VideoCommon
