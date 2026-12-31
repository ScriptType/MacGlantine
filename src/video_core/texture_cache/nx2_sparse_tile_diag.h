// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#ifdef NX2_COH_DIAG
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <utility>
#include <fmt/format.h>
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
/// Images that are looked up anew because other memory came under them (UnmapGPUMemory), without a switch: how many and how much, and the most in one picture.
/// Each is loaded whole at its next use. Under the texture cache's lock.
struct Anew {
    struct Sum {
        u64 images, bytes;
    };
    struct Largest {
        u64 bytes, address;
        u32 width, height, layers, format;
    };
    Sum now{}, all{}, most{}, not_saved{}; ///< `now`: of this picture. `most`: each the most of any picture. `not_saved`: had bytes nobody else had, and no save took them
    Largest largest{};
    u64 pictures{}, with{};
    void Add(const Largest& image, bool lost) noexcept {
        ++now.images;
        now.bytes += image.bytes;
        if (lost) ++not_saved.images, not_saved.bytes += image.bytes;
        if (image.bytes > largest.bytes) largest = image;
    }
    /// At the end of a picture. True: time for the line.
    [[nodiscard]] bool Frame() noexcept {
        all.images += now.images;
        all.bytes += now.bytes;
        most.images = (std::max)(most.images, now.images);
        most.bytes = (std::max)(most.bytes, now.bytes);
        with += now.images != 0;
        now = {};
        return ++pictures % 600 == 0;
    }
    [[nodiscard]] std::string Text() const {
        const auto mib = [](u64 bytes) { return static_cast<double>(bytes) / (1 << 20); };
        if (all.images == 0) return fmt::format("nx2remap anew NOT_EXERCISED: pictures={}", pictures);
        return fmt::format("nx2remap anew: pictures={} with={} images={} mib={:.1f}; a picture of those: images={:.1f} mib={:.1f}, most images={} mib={:.1f}; not saved images={} mib={:.1f}; largest {:#x} {}x{} layers {} format {} mib={:.1f}",
                           pictures, with, all.images, mib(all.bytes), static_cast<double>(all.images) / with, mib(all.bytes) / with, most.images, mib(most.bytes), not_saved.images, mib(not_saved.bytes),
                           largest.address, largest.width, largest.height, largest.layers, largest.format, mib(largest.bytes));
    }
};
inline Anew anew;
} // namespace VideoCommon::RemapDiag
#endif
