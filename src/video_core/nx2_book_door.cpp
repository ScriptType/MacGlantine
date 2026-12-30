// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later


#include "video_core/nx2_book_door.h"
#include "video_core/nx2_coh_book.h"

#include "common/logging.h"
#include "core/core.h"
#include "common/nx2_page_gate.h"
#include "video_core/nx2_coh_store.h"
#include "video_core/nx2_coh_book_feed.h"

namespace VideoCommon::BookDoor {
namespace Feed = CohBook::Feed;
namespace {
CohBook::Tally stores{}, writes{}, unpublished{};
} // Anonymous namespace

#ifdef NX2_COH_DIAG
u64 TracePicture() noexcept {
    const u64 p = Core::g_nx2_present_count.load(std::memory_order_relaxed);
    return trace_draw && p >= trace_draw - 4 && p <= trace_draw + 4 ? p : 0;
}
#endif

void Report() noexcept {
    LOG_INFO(HW_GPU, "coh_book door: told: stores={} writes of the chip={} (left to their stores: {})",
             stores.load(), writes.load(), unpublished.load());
#ifdef NX2_COH_DIAG
    const u64 wrong = Coh::store_wrong.load(), checked = Coh::store_checks.load();
    LOG_INFO(HW_GPU, "coh_book store exclusions {}: checked={} wrong={}", wrong ? "WRONG" : checked ? "RIGHT" : "NOT_EXERCISED", checked, wrong);
#endif
}

void Stored(u64 begin, u64 end, u64 number) noexcept {
    if (begin >= end) return;
    stores.fetch_add(1, std::memory_order_relaxed);
    const Feed::GateWatch watch{begin, end, number};
    Feed::Stored(begin, end);
}

bool Active() noexcept {
    return decide && Feed::Running();
}

void StoredPhysical(const u8* at, u64 size, u64 device, [[maybe_unused]] u64 number) noexcept {
    if (!Active() || !size) return;
    const u64 place = reinterpret_cast<u64>(at) - reinterpret_cast<u64>(Common::PageGate::g_backing);
    stores.fetch_add(1, std::memory_order_relaxed);
#ifdef NX2_COH_DIAG
    const Feed::GateWatch watch{device, device + size, device ? number : 0};
#endif
    Feed::StoredAt(place, size, device);
}

namespace {
[[gnu::noinline]] void TellRow(u64 place, u64 device, std::span<const StoreShort::Block> row, [[maybe_unused]] u64 number) noexcept {
    for (const StoreShort::Block& b : row) {
        const u64 in = b.dest & (InvalSkip::PageFlags::PAGE_SIZE - 1);
        stores.fetch_add(1, std::memory_order_relaxed);
#ifdef NX2_COH_DIAG
        const Feed::GateWatch watch{device + in, device + in + b.size, number++};
#endif
        Feed::StoredAt(place + in, b.size, device + in);
    }
}
} // Anonymous namespace

void StoredRow(const u8* page, u64 device, std::span<const StoreShort::Block> row, u64 first) noexcept {
    const u64 place = reinterpret_cast<u64>(page) - reinterpret_cast<u64>(Common::PageGate::g_backing);
    if (!Feed::RowUnheard(place, device, row)) TellRow(place, device, row, first);
}

void Emitted(u8 view, u8 kind, bool certain, u64 begin, u64 size, u64 number) noexcept {
    // (a bind is told where it is resolved, an image at its own write, a page that opens or closes stores nothing)
    if (size == 0 || kind == Coh::KindBind || kind == Coh::KindUnprotect || kind == Coh::KindReprotect || view == Coh::ViewImage || (Coh::ProdState() & 3) != 0) return;
    if (number == 0) {
        unpublished.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (view == Coh::ViewRam) return Stored(begin, begin + size, number);
    writes.fetch_add(1, std::memory_order_relaxed);
    Feed::Written(view == Coh::ViewDirect, begin, begin + size, !certain && Feed::Now().dma != Feed::Dma::Copy); // (a plain copy writes all it names)
}

} // namespace VideoCommon::BookDoor

