// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#ifdef NX2_COH_DIAG
#include <algorithm>
#include <atomic>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/common_types.h"

namespace VideoCommon {

/// Releases and reductions stored into guest memory over window writes that no "done" has told of yet (DirectMemory::NoteRelease). Their page is closed to
/// reads for the count, so that a core's next read of it is seen.
struct LooseStores {
    struct Store {
        u32 from{}, to{};
        u64 tick{}; ///< Of the newest window write then
    };
    std::atomic<u64> stores{};     ///< Such stores
    std::atomic<u64> unseen{};     ///< ... on a page whose reads cannot be seen (not closable, or marked)
    std::atomic<u64> page_reads{}; ///< Cores that came to such a page before the chip was through or a done had told it, at any byte
    std::atomic<u64> sign_reads{}; ///< ... and wanted such a byte (or it is not known what they wanted): 0 expected
    std::atomic<u64> named{};      ///< Lines about them
    std::mutex mutex;
    std::unordered_map<u64, std::vector<Store>> pages;

    /// A "done" has promised all of it.
    void Told() {
        std::scoped_lock lock{mutex};
        pages.clear();
    }
    /// Pages were opened: what is left on one that is not shut any more would not be seen. How many of them.
    template <typename Shut>
    [[nodiscard]] u64 Opened(u64 gpu, Shut&& shut) {
        std::scoped_lock lock{mutex};
        u64 lost = 0;
        std::erase_if(pages, [&](auto& at) {
            if (shut(at.first)) {
                return false;
            }
            lost += std::ranges::count_if(at.second, [&](const Store& s) { return s.tick > gpu; });
            return true;
        });
        return lost;
    }
    /// `gpu`: the chip is through with this tick.
    void Stored(u64 page, u32 from, u32 to, u64 tick, u64 gpu) {
        std::scoped_lock lock{mutex};
        ++stores;
        auto& on = pages[page];
        std::erase_if(on, [&](const Store& s) { return s.tick <= gpu || (s.from >= from && s.to <= to); });
        on.push_back({from, to, tick});
    }
    /// A core has come to the page and wants [from, to) (nothing: not known).
    /// Returns the store it met, if it wanted such a byte.
    std::optional<Store> Read(u64 page, u32 from, u32 to, u64 gpu) {
        std::scoped_lock lock{mutex};
        const auto it = pages.find(page);
        if (it == pages.end()) {
            return {};
        }
        std::erase_if(it->second, [&](const Store& s) { return s.tick <= gpu; });
        if (it->second.empty()) {
            pages.erase(it);
            return {};
        }
        ++page_reads;
        const auto met = std::ranges::find_if(it->second, [&](const Store& s) { return from == to || (s.from < to && from < s.to); });
        if (met == it->second.end()) {
            return {};
        }
        ++sign_reads;
        const Store seen = *met;
        it->second.erase(met); // (counted; the page opens now)
        return seen;
    }
};

} // namespace VideoCommon
#endif
