// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#ifdef NX2_COH_DIAG
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <utility>
#include "common/nx2_direct_hook.h"

namespace VideoCommon::RemapDiag {
using Count = std::atomic<u64>;
inline const bool enabled = [] {
    const auto* value = std::getenv("L4_REMAP_CENSUS");
    return value && std::string_view{value} == "1";
}();

enum Route { Notice, Delete, Device, Routes };
enum Result { Clean, Unsupported, Deferred, Queued, Stale, May, Unknown, Proven, Results };
struct Evidence {
    bool dirty, supported, deferred, queued, stale, may, certified;
};
constexpr Result Classify(Evidence e) {
    if (!e.dirty) return Clean;
    if (!e.supported) return Unsupported;
    if (e.deferred) return Deferred;
    if (e.queued) return e.stale ? Stale : Queued;
    if (e.may) return May;
    return e.certified ? Proven : Unknown;
}

// The changed-run notice coalesces adjacent pages even across different transitions.
// Keep the mask on the packet, not in a table keyed by a possibly recycled GVA.
enum Change : unsigned { Initial = 1, Replace = 2, Remove = 4, Big = 8 };
inline thread_local unsigned changes{};
inline Count pages[2][3]{}, counts[Routes][Results]{}, paths[16]{}, tile{}, partial{}, retires{}, matched{};
inline thread_local std::pair<u64, u64> retiring{};
inline void Page(bool big, bool mapped, bool replaced) {
    if (!enabled) return;
    const unsigned kind = replaced ? 1 : mapped ? 0 : 2;
    pages[big][kind].fetch_add(1, std::memory_order_relaxed);
    changes |= (1U << kind) | (big ? Big : 0U);
}

// DeviceMemoryManager::Unmap calls the bound rasterizer synchronously between
// this observer and Retire. A lost hook or unmatched notice is a coverage gap.
inline void DeviceNote(u64 address, u64 size, bool mapped) {
    retiring = {};
    if (!mapped && address && size) {
        retiring = {address, size};
        ++retires;
    }
}
inline bool TakeDevice(u64 address, u64 size) {
    if (std::exchange(retiring, {}) != std::pair{address, size} || !address || !size) return false;
    ++matched;
    return true;
}
inline void Report() {
    for (unsigned r = 0; r < Routes; ++r) {
        const auto& c = counts[r];
        std::fprintf(stderr, "L4_REMAP route=%u clean=%llu unsupported=%llu deferred=%llu queued=%llu stale=%llu may=%llu unknown=%llu proven=%llu\n",
                     r, c[Clean].load(), c[Unsupported].load(), c[Deferred].load(), c[Queued].load(),
                     c[Stale].load(), c[May].load(), c[Unknown].load(), c[Proven].load());
    }
    for (unsigned i = 0; i < 16; ++i) {
        if (paths[i].load()) std::fprintf(stderr, "L4_REMAP mask=%u candidates=%llu\n", i, paths[i].load());
    }
    std::fprintf(stderr, "L4_REMAP final small_initial=%llu small_replace=%llu small_remove=%llu big_initial=%llu big_replace=%llu big_remove=%llu tile=%llu partial=%llu retires=%llu matched=%llu hook=%d\n",
                 pages[0][0].load(), pages[0][1].load(), pages[0][2].load(), pages[1][0].load(),
                 pages[1][1].load(), pages[1][2].load(), tile.load(), partial.load(), retires.load(),
                 matched.load(), Common::Nx2Direct::g_device_map_note.load() == DeviceNote);
}
inline void Install() {
    if (!enabled) return;
    static const int registered = std::atexit(Report);
    (void)registered;
    // Never evict the legacy cost census if requested alongside this probe.
    decltype(&DeviceNote) empty = nullptr;
    Common::Nx2Direct::g_device_map_note.compare_exchange_strong(empty, DeviceNote);
}
} // namespace VideoCommon::RemapDiag
#endif
