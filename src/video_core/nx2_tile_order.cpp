// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include <fmt/format.h>

#include "common/logging.h"
#include "video_core/nx2_tile_order.h"

namespace Tegra::TileOrder {
namespace {
constexpr size_t Ways = static_cast<size_t>(By::Count);
constexpr std::array<const char*, Ways> way_names{"request 211", "request 216", "nvhost-as-gpu"};
std::array<std::array<std::atomic<u64>, 3>, Ways> mappings{}; ///< With 0, with 1, with another value
std::atomic<u64> pictures{};
std::atomic<bool> late{};

u64 Plain() noexcept {
    u64 sum = 0;
    for (const auto& way : mappings) sum += way[0].load(std::memory_order_relaxed);
    return sum;
}

#ifdef NX2_COH_DIAG
constexpr std::array<const char*, static_cast<size_t>(Use::Count)> use_names{"textures", "targets", "dma", "blits", "uploads", "presented", "videos"};
/// What each mapping said, against the order the surfaces in it are taken in.
struct Ranges {
    struct Tally {
        u64 right{}, wrong{}, unknown{};
    };
    std::mutex mutex;
    std::map<u64, std::pair<u64, bool>> list; ///< Begin: end, raw. They do not overlap; the newest wins
    std::array<Tally, static_cast<size_t>(Use::Count)> tally{};
    u64 lines{};

    void Map(u64 begin, u64 size, bool raw) {
        const u64 end = begin + size;
        auto it = list.lower_bound(begin);
        if (it != list.begin()) --it;
        while (it != list.end() && it->first < end) {
            const auto [lo, rest] = *it;
            const auto [hi, was] = rest;
            if (hi <= begin) {
                ++it;
                continue;
            }
            it = list.erase(it);
            if (lo < begin) list[lo] = {begin, was};
            if (hi > end) it = list.insert_or_assign(end, std::pair{hi, was}).first;
        }
        list[begin] = {end, raw};
    }
    void Count(Use use, std::optional<bool> raw, bool native, u64 at) {
        Tally& t = tally[static_cast<size_t>(use)];
        if (!raw) {
            ++t.unknown;
        } else if (*raw == !native) {
            ++t.right;
        } else {
            ++t.wrong;
            if (lines++ < 16) LOG_ERROR(HW_GPU, "coh_order surface WRONG: one of the {} at {:#x} is taken in Switch {} order, its own mapping or description says the other", use_names[static_cast<size_t>(use)], at, native ? 2 : 1);
        }
    }
    void Look(Use use, u64 at, bool native) {
        const auto next = list.upper_bound(at);
        const bool there = next != list.begin() && at < std::prev(next)->second.first;
        Count(use, there ? std::optional{std::prev(next)->second.second} : std::nullopt, native, at);
    }
    [[nodiscard]] const char* Verdict() const {
        u64 wrong = 0;
        for (const Tally& t : tally) wrong += t.wrong;
        const auto seen = [&](Use use) { return tally[static_cast<size_t>(use)].right != 0; };
        return wrong != 0 ? "WRONG" : seen(Use::Texture) && seen(Use::Target) && seen(Use::Present) ? "RIGHT" : "NOT_EXERCISED";
    }
};
Ranges ranges;
#endif
} // Anonymous namespace

void Reset() noexcept {
    detail::switch1.store(false, std::memory_order_release);
    for (auto& way : mappings) {
        for (auto& count : way) count.store(0, std::memory_order_relaxed);
    }
    pictures.store(0, std::memory_order_relaxed);
    late.store(false, std::memory_order_relaxed);
#ifdef NX2_COH_DIAG
    std::scoped_lock lock{ranges.mutex};
    ranges.list.clear();
    ranges.tally = {};
    ranges.lines = 0;
#endif
}

void Declare(By by, u32 raw, u64 gpu, u64 size) noexcept {
    const size_t way = static_cast<size_t>(by);
    mappings[way][raw < 2 ? raw : 2].fetch_add(1, std::memory_order_relaxed);
    if (raw > 1) {
        static std::atomic<u32> lines{};
        if (lines.fetch_add(1, std::memory_order_relaxed) < 4) LOG_ERROR(HW_GPU, "coh_order mode WRONG: {} maps {:#x}+{:#x} with {}: neither 0 nor 1, left out", way_names[way], gpu, size, raw);
        return;
    }
#ifdef NX2_COH_DIAG
    try {
        std::scoped_lock lock{ranges.mutex};
        ranges.Map(gpu, size, raw != 0);
    } catch (...) { // (no memory: these surfaces are "unknown")
    }
#endif
    if (raw == 0 || detail::switch1.exchange(true, std::memory_order_acq_rel)) return;
    LOG_INFO(HW_GPU, "coh_order declared: Switch 1, by {} at {:#x}+{:#x} after {} plain mappings", way_names[way], gpu, size, Plain());
    if (const u64 before = pictures.load(std::memory_order_relaxed); before != 0) {
        // It holds for all that follows. Those before keep the order they were made with, and land in it.
        late.store(true, std::memory_order_relaxed);
        LOG_ERROR(HW_GPU, "coh_order declared WRONG: after {} tiled pictures were made in the other one", before);
    }
}

void TiledPicture(bool native) noexcept {
    if (pictures.fetch_add(1, std::memory_order_relaxed) == 0) {
        LOG_INFO(HW_GPU, "coh_order: the first tiled picture is made in Switch {} order, after {} plain mappings", native ? 2 : 1, Plain());
    }
}

void Report() noexcept {
    std::string ways;
    u64 odd = 0, all = 0;
    for (size_t i = 0; i < Ways; ++i) {
        ways += fmt::format(" {}: with 0 {}, with 1 {}, other {};", way_names[i], mappings[i][0].load(), mappings[i][1].load(), mappings[i][2].load());
        odd += mappings[i][2].load();
        for (const auto& count : mappings[i]) all += count.load();
    }
    if (all == 0) return; // (a Switch 1 program: nobody declares)
    const u64 made = pictures.load(std::memory_order_relaxed);
    LOG_INFO(HW_GPU, "coh_order game {}: Switch {},{} tiled pictures {}", late.load() || odd != 0 ? "WRONG" : made != 0 ? "RIGHT" : "NOT_EXERCISED", IsSwitch1() ? 1 : 2, ways, made);
#ifdef NX2_COH_DIAG
    std::scoped_lock lock{ranges.mutex};
    std::string uses;
    for (size_t i = 0; i < use_names.size(); ++i) {
        const Ranges::Tally& t = ranges.tally[i];
        uses += fmt::format(" {}={},{},{}", use_names[i], t.right, t.wrong, t.unknown);
    }
    // The planted fault: one tiled texture in a mapping that says the other order.
    Ranges planted;
    planted.lines = 16;
    planted.Map(0x1000, 0x1000, !IsSwitch1());
    planted.Look(Use::Texture, 0x1800, !IsSwitch1());
    const bool found = std::string_view{planted.Verdict()} == "WRONG";
    LOG_INFO(HW_GPU, "coh_order check {}: planted fault {}; right, wrong, no mapping known:{}", found ? ranges.Verdict() : "WRONG", found ? "found" : "not found", uses);
    const Ranges::Tally& videos = ranges.tally[static_cast<size_t>(Use::Video)];
    LOG_INFO(HW_GPU, "coh_order videos {}: frames {}, {} of them in another order than their description, {} with an unknown one", videos.wrong != 0 ? "WRONG" : videos.right != 0 ? "RIGHT" : "NOT_EXERCISED",
             videos.right + videos.wrong + videos.unknown, videos.wrong, videos.unknown);
#endif
}

#ifdef NX2_COH_DIAG
void Check(Use use, u64 gpu, bool native) noexcept {
    std::scoped_lock lock{ranges.mutex};
    ranges.Look(use, gpu, native);
}
void CheckFormat(Use use, u32 format, bool native) noexcept {
    std::scoped_lock lock{ranges.mutex};
    ranges.Count(use, format == 1 || format == 2 ? std::optional{format == 2} : std::nullopt, native, 0);
}
#endif

} // namespace Tegra::TileOrder
