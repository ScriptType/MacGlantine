// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstdlib>
#include <span>
#include <string_view>

#include "common/common_types.h"
#include "video_core/nx2_store_short.h"

/// The book (nx2_coh_book.h, RULES-BOOK.md 3.7a) alone says who has the newest bytes of guest memory, what is fetched
/// before a use, which pages stay closed and what is saved before a view leaves.
namespace VideoCommon::BookDoor {

inline constexpr bool decide = true;
#ifdef NX2_COH_DIAG
/// EDEN_NX2_QUERY_TRACE=draw:N (DIAG only, either book): commands and reports
/// around present N, individual draws at N. No additional read of guest memory.
inline const u64 trace_draw = []() -> u64 {
    const char* const text = std::getenv("EDEN_NX2_QUERY_TRACE");
    if (!text || !std::string_view{text}.starts_with("draw:")) return 0;
    char* end{};
    const u64 n = std::strtoull(text + 5, &end, 10);
    return *end == 0 && n > 4 && n <= 0xffffffff ? n : 0;
}();
[[nodiscard]] u64 TracePicture() noexcept;
#else
inline constexpr u64 trace_draw = 0;
[[nodiscard]] constexpr u64 TracePicture() noexcept { return 0; }
#endif

void Report() noexcept;
/// W1: bytes of the game are in memory over [begin, end), under the stripe they were written in. `number`: of the store, for the census.
void Stored(u64 begin, u64 end, u64 number) noexcept;
/// The active operation book, not merely the process option. False during load, drill and teardown.
[[nodiscard]] bool Active() noexcept;
/// W1 under the backing stripe. A device address is evidence for the diagnostic gate only.
void StoredPhysical(const u8* at, u64 size, u64 device, u64 number) noexcept;
/// The same for stores that follow each other in one page (page and device: its beginning), behind their bytes and one full fence. Numbers from `first` on.
void StoredRow(const u8* page, u64 device, std::span<const StoreShort::Block> stores, u64 first) noexcept;
/// A write as the fabric emits it (Coh::EmitRange): into memory it is a store, through a buffer copy or a window a write of the chip.
/// `number` 0: nothing was published (a gather's rounded chunks: their bytes were told where they were stored).
void Emitted(u8 view, u8 kind, bool certain, u64 begin, u64 size, u64 number) noexcept;

} // namespace VideoCommon::BookDoor
