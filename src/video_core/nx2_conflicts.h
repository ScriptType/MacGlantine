// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#ifdef NX2_COH_DIAG

#include <algorithm>
#include <map>
#include <mutex>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "common/common_types.h"
#include "common/logging.h"

/// Diagnosis only, decides nothing: a core that comes to a page while the GPU work on it is under way (DirectMemory::WaitOwnership): which page,
/// which instruction, how many bytes the whole access wants and whether the GPU writes any of them, whose work it waits for, and which
/// bindings become copies because of it. Line nx2conflict, with the switch EDEN_NX2_EARLY_DONE on or off.
namespace VideoCommon::Conflicts {

/// What the faulting core executes. Set by the hypervisor's fault handler around the wait.
struct Access {
    u64 pc{};
    u32 bytes{}; ///< Of the whole instruction; 0: not decoded
};
inline thread_local Access t_access;

struct Seen {
    u64 page{}, device{}; ///< Backing page; device address of the access, 0: not known or not the only one
    u32 offset{};         ///< In the page
    bool write{};
    bool first_beside{}; ///< A read: the GPU does not write the first byte
    bool all_beside{};   ///< ... none of the bytes on this page. Only with a decoded size
    bool crosses{};      ///< It goes on into the next page
    bool maybe_told{};   ///< The tick is one that a "done" told early can have left open
    bool unsent{};       ///< The work was not submitted yet
    bool save_due{};     ///< A save is owed to the page
    bool hot{};          ///< A store that made the page hot
};

struct Row {
    u64 n{}, us{}, longest{}, first_beside{}, all_beside{}, undecoded{}, crosses{}, maybe_told{}, unsent{}, save_due{}, hot{};
    u64 device{};
    u32 low{~0U}, high{}, bytes{}; ///< Offsets in the page met; the largest access
};
struct Copies {
    u64 bindings{}, written{}, kib{};
};
inline std::mutex mutex;
inline std::map<std::tuple<u64, u64, bool>, Row> rows; ///< Page, instruction, store
inline std::unordered_map<u64, Copies> copies;         ///< By hot device page
inline Copies alias;                                   ///< Bindings that follow one of those (overlap with a writer)
inline u32 logged{};

inline void Add(const Seen& seen, const Access& access, u64 us) {
    std::scoped_lock lock{mutex};
    Row& row = rows[{seen.page, access.pc, seen.write}];
    ++row.n;
    row.us += us;
    row.longest = (std::max)(row.longest, us);
    row.first_beside += seen.first_beside;
    row.all_beside += seen.all_beside;
    row.undecoded += access.bytes == 0;
    row.crosses += seen.crosses;
    row.maybe_told += seen.maybe_told;
    row.unsent += seen.unsent;
    row.save_due += seen.save_due;
    row.hot += seen.hot;
    row.device = seen.device;
    row.low = (std::min)(row.low, seen.offset);
    row.high = (std::max)(row.high, seen.offset + access.bytes);
    row.bytes = (std::max)(row.bytes, access.bytes);
    if (logged++ < 4) { // the first ones of each span
        LOG_INFO(HW_GPU, "nx2conflict first: {} pc={:#x} bytes={} backing={:#x} device={:#x} waited_us={} beside={}/{} maybe_told={} unsent={} save_due={} hot={}",
                 seen.write ? "store" : "read", access.pc, access.bytes, (seen.page << 12) + seen.offset, seen.device, us, seen.first_beside, seen.all_beside,
                 seen.maybe_told, seen.unsent, seen.save_due, seen.hot);
    }
}

inline void Copied(u64 hot_device_page, u64 size, bool written) {
    std::scoped_lock lock{mutex};
    Copies& at = copies[hot_device_page];
    ++at.bindings;
    at.written += written;
    at.kib += size >> 10;
}

inline void Alias(u64 size, bool written) {
    std::scoped_lock lock{mutex};
    ++alias.bindings;
    alias.written += written;
    alias.kib += size >> 10;
}

inline void Print(u64 picture) {
    std::scoped_lock lock{mutex};
    for (const bool write : {false, true}) {
        Row sum;
        std::vector<std::pair<const std::tuple<u64, u64, bool>*, const Row*>> order;
        for (const auto& [key, row] : rows) {
            if (std::get<2>(key) != write) {
                continue;
            }
            order.emplace_back(&key, &row);
            sum.n += row.n;
            sum.us += row.us;
            sum.longest = (std::max)(sum.longest, row.longest);
            sum.first_beside += row.first_beside;
            sum.all_beside += row.all_beside;
            sum.undecoded += row.undecoded;
            sum.crosses += row.crosses;
            sum.maybe_told += row.maybe_told;
            sum.unsent += row.unsent;
            sum.save_due += row.save_due;
            sum.hot += row.hot;
        }
        LOG_INFO(HW_GPU, "nx2conflict 600 pictures to {}: {} waited n={} us={} longest_us={} places={} | first_byte_beside={} all_bytes_beside={} undecoded={} crosses={} maybe_told={} unsent={} save_due={} made_hot={}",
                 picture, write ? "stores" : "reads", sum.n, sum.us, sum.longest, order.size(), sum.first_beside, sum.all_beside, sum.undecoded, sum.crosses,
                 sum.maybe_told, sum.unsent, sum.save_due, sum.hot);
        std::ranges::sort(order, [](const auto& a, const auto& b) { return a.second->us > b.second->us; });
        for (size_t i = 0; i < (std::min<size_t>)(order.size(), 10); ++i) {
            const Row& row = *order[i].second;
            LOG_INFO(HW_GPU, "nx2conflict   {} pc={:#x} backing={:#x}+{:#x}..{:#x} device={:#x} access={} n={} us={} longest_us={} first/all_beside={}/{} maybe_told={} unsent={} save_due={} hot={}",
                     write ? "store" : "read", std::get<1>(*order[i].first), std::get<0>(*order[i].first) << 12, row.low, row.high, row.device, row.bytes, row.n, row.us,
                     row.longest, row.first_beside, row.all_beside, row.maybe_told, row.unsent, row.save_due, row.hot);
        }
    }
    Copies all;
    std::vector<std::pair<u64, Copies>> order{copies.begin(), copies.end()};
    for (const auto& [page, at] : order) {
        all.bindings += at.bindings;
        all.written += at.written;
        all.kib += at.kib;
    }
    std::ranges::sort(order, [](const auto& a, const auto& b) { return a.second.bindings > b.second.bindings; });
    std::string most;
    for (size_t i = 0; i < (std::min<size_t>)(order.size(), 10); ++i) {
        most += fmt::format(" {:#x}:{}({} written, {} KiB)", order[i].first << 12, order[i].second.bindings, order[i].second.written, order[i].second.kib);
    }
    LOG_INFO(HW_GPU, "nx2conflict 600 pictures to {}: bindings over a hot page={} (written={} KiB={}) hot_pages={} | that follow one of them={} (written={} KiB={}) | by hot page (device):{}",
             picture, all.bindings, all.written, all.kib, order.size(), alias.bindings, alias.written, alias.kib, most);
    rows.clear();
    copies.clear();
    alias = {};
    logged = 0;
}

} // namespace VideoCommon::Conflicts

#endif
