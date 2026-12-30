// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <atomic>

#include "common/common_types.h"

namespace Core {

/// DeviceMemoryManager::AnyBackingMultiMapped for one who asks again and again over a large range: a native indirect draw binds hundreds of megabytes
/// of indices, and nobody knows which of them it reads. The pages walked stay known while MappingGeneration stands: a copy of the manager's facts that
/// carries the manager's number, never told and never asked under another one. For one thread, or under one lock.
class WalkedMappings {
public:
    template <class Manager>
    [[nodiscard]] bool AnyMulti(const Manager& manager, u64 first, u64 end) {
        if (first >= end) return false;
        const u64 now = manager.MappingGeneration();
        if (now & 1) return manager.FirstMultiMapped(first, end) != end; // (they are changing)
        if (now != generation) {
            generation = now;
            from = to = 0;
            multi = None;
        }
        if (first <= multi && multi < end) return true;
        if (from <= first && end <= to) return false;
        // What touches the known pages needs only the rest walked, else it begins anew.
        const bool touches = first <= to && from <= end && from < to;
        const u64 low_end = touches ? (std::max)(first, from) : end, high = touches ? (std::min)(end, to) : end;
        u64 found = first < low_end ? manager.FirstMultiMapped(first, low_end) : low_end;
        bool any = found != low_end;
        if (!any && high < end) any = (found = manager.FirstMultiMapped(high, end)) != end;
        std::atomic_thread_fence(std::memory_order_acquire); // (who saw a page change meanwhile finds another number at the next question)
        if (any) {
            multi = found;
        } else {
            from = touches ? (std::min)(from, first) : first;
            to = touches ? (std::max)(to, end) : end;
        }
        return any;
    }

private:
    static constexpr u64 None = ~u64{0};
    u64 generation{};  ///< Under which the rest was walked; 0: nothing is known
    u64 from{}, to{};  ///< Pages with one device address each
    u64 multi{None};   ///< A page with several, or with none
};

} // namespace Core
