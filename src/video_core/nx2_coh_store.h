// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "video_core/nx2_coh.h"

namespace VideoCommon::Coh {
#ifdef NX2_COH_DIAG
inline std::atomic<u64> store_checks{}, store_wrong{};
#endif

/// ProdState's two low bits: this thread is in the self-test or in a materialisation, its stores are none of the game's. Both lie inside an ImageExclusion,
/// so a count of 0 answers for every thread without its thread-local state. Another count may be another thread's: then this one's state is asked.
[[nodiscard]] inline bool StoreExcluded() noexcept {
    const bool excluded = image_exclusions.load(std::memory_order_relaxed) != 0 && (ProdState() & 3) != 0;
#ifdef NX2_COH_DIAG
    store_checks.fetch_add(1, std::memory_order_relaxed);
    if (excluded != ((ProdState() & 3) != 0)) store_wrong.fetch_add(1, std::memory_order_relaxed);
#endif
    return excluded;
}
} // namespace VideoCommon::Coh
