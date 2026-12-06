// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <limits>
#include <map>
#include <optional>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "common/logging.h"

namespace Service::Nvidia::Devices {

class Nx2GpuMappingTable {
public:
    struct Range {
        u64 gpu;
        u64 cpu;
        u64 size;
    };
    struct Change {
        Range range;
        bool map;
        bool native;
    };
    struct Update {
        bool success{};
        u64 lease{};
        std::vector<Change> changes;
    };

    static bool Valid(u64 address, u64 size) {
        return size != 0 && size <= std::numeric_limits<u64>::max() - address;
    }

    static std::optional<Range> ImageRange(u64 address, u64 bound, u64 offset, u64 size) {
        if (address == 0 || size == 0 || offset > bound || size > bound - offset ||
            !Valid(address, bound)) {
            return std::nullopt;
        }
        const u64 first = address + offset;
        const u64 last = first + size - 1;
        if (last > std::numeric_limits<u64>::max() - 0x1000) {
            return std::nullopt;
        }
        const u64 start = first & ~u64{0xfff};
        const u64 end = (last + 0x1000) & ~u64{0xfff};
        if (start < address || end > address + bound) {
            return std::nullopt;
        }
        return Range{start, start, end - start};
    }

    bool HasNativeOverlap(u64 gpu, u64 size) const {
        for (const auto& [id, range] : leases) {
            if (Overlaps(gpu, size, range.gpu, range.size)) {
                return true;
            }
        }
        return false;
    }

    Update Map(u64 gpu, u64 cpu, u64 size) {
        if (!Valid(gpu, size) || !Valid(cpu, size)) {
            return {};
        }
        for (const auto& [id, lease] : leases) {
            if (Overlaps(gpu, size, lease.gpu, lease.size) && cpu != gpu) {
                return {};
            }
        }
        const auto full_before = VerifyBefore();
        const auto before = Capture(gpu, size);
        Trim(gpu, size);
        const auto position = std::upper_bound(mappings.begin(), mappings.end(), gpu,
                                               [](u64 address, const Range& range) {
            return address < range.gpu;
        });
        mappings.insert(position, {gpu, cpu, size});
        return {true, 0, Changes(before, gpu, size, full_before)};
    }

    Update Unmap(u64 gpu, u64 size) {
        if (!Valid(gpu, size)) {
            return {};
        }
        const auto full_before = VerifyBefore();
        const auto before = Capture(gpu, size);
        Trim(gpu, size);
        return {true, 0, Changes(before, gpu, size, full_before)};
    }

    Update Acquire(u64 address, u64 size) {
        if (!Valid(address, size)) {
            return {};
        }
        for (const auto& range : mappings) {
            if (Overlaps(address, size, range.gpu, range.size) && range.cpu != range.gpu) {
                return {};
            }
        }
        const auto full_before = VerifyBefore();
        const auto before = Capture(address, size);
        const u64 id = next_lease++;
        leases.emplace(id, Range{address, address, size});
        return {true, id, Changes(before, address, size, full_before)};
    }

    Update Release(u64 id) {
        const auto it = leases.find(id);
        if (it == leases.end()) {
            return {};
        }
        const Range lease = it->second;
        const auto full_before = VerifyBefore();
        const auto before = Capture(lease.gpu, lease.size);
        leases.erase(it);
        return {true, 0, Changes(before, lease.gpu, lease.size, full_before)};
    }

    bool UsesBacking(u64 cpu, u64 size) const {
        for (const auto& range : mappings) {
            if (Overlaps(cpu, size, range.cpu, range.size)) {
                return true;
            }
        }
        for (const auto& [id, range] : leases) {
            if (Overlaps(cpu, size, range.cpu, range.size)) {
                return true;
            }
        }
        return false;
    }

    /// The parts of the mappings (not the leases) that reach backing [cpu, cpu + size), each as
    /// its GPU address, the backing address it starts at and its size.
    std::vector<Range> MappedInto(u64 cpu, u64 size) const {
        std::vector<Range> result;
        if (!Valid(cpu, size)) {
            return result;
        }
        for (const auto& range : mappings) {
            const u64 first = (std::max)(range.cpu, cpu);
            const u64 last = (std::min)(range.cpu + range.size, cpu + size);
            if (first < last) {
                result.push_back({range.gpu + (first - range.cpu), first, last - first});
            }
        }
        return result;
    }

    std::vector<Range> Effective() const {
        if (leases.empty()) {
            return mappings;
        }
        std::vector<u64> boundaries;
        for (const auto& range : mappings) {
            boundaries.push_back(range.gpu);
            boundaries.push_back(range.gpu + range.size);
        }
        for (const auto& [id, range] : leases) {
            boundaries.push_back(range.gpu);
            boundaries.push_back(range.gpu + range.size);
        }
        Sort(boundaries);
        std::vector<Range> result;
        for (size_t i = 1; i < boundaries.size(); ++i) {
            const u64 start = boundaries[i - 1];
            if (const auto cpu = Lookup(start)) {
                const u64 size = boundaries[i] - start;
                if (!result.empty() && result.back().gpu + result.back().size == start &&
                    result.back().cpu + result.back().size == *cpu) {
                    result.back().size += size;
                } else {
                    result.push_back({start, *cpu, size});
                }
            }
        }
        return result;
    }

    void Reset() {
        mappings.clear();
        leases.clear();
    }

private:
    /// What decides the addresses in one range of GPU addresses, on one side of a change.
    struct Window {
        std::vector<Range> mappings; ///< Those overlapping the range, by GPU address
        std::vector<Range> leases;   ///< Those overlapping the range
        bool any_leases{};           ///< Whether the table had any lease (Effective joins ranges)
    };

    /// EDEN_NX2_GPUMAP_VERIFY=<n> also computes every n-th change list from the whole table, as
    /// before the delta, and logs any difference.
    std::optional<std::vector<Range>> VerifyBefore() const {
        static const u64 verify_every = [] {
            const char* value = std::getenv("EDEN_NX2_GPUMAP_VERIFY");
            return value ? std::strtoull(value, nullptr, 10) : u64{0};
        }();
        static std::atomic<u64> calls{};
        if (verify_every == 0 ||
            calls.fetch_add(1, std::memory_order_relaxed) % verify_every != 0) [[likely]] {
            return std::nullopt;
        }
        return Effective();
    }

    Window Capture(u64 gpu, u64 size) const {
        Window window;
        const u64 end = gpu + size;
        auto it = std::partition_point(mappings.begin(), mappings.end(), [&](const Range& range) {
            return range.gpu + range.size <= gpu;
        });
        for (; it != mappings.end() && it->gpu < end; ++it) {
            window.mappings.push_back(*it);
        }
        for (const auto& [id, range] : leases) {
            if (Overlaps(gpu, size, range.gpu, range.size)) {
                window.leases.push_back(range);
            }
        }
        window.any_leases = !leases.empty();
        return window;
    }

    static std::optional<u64> Lookup(const Window& window, u64 gpu) {
        if (const auto cpu = Lookup(window.mappings, gpu)) {
            return cpu;
        }
        for (const auto& range : window.leases) {
            if (gpu >= range.gpu && gpu - range.gpu < range.size) {
                return gpu;
            }
        }
        return std::nullopt;
    }

    /// Difference(before) for a change that only touched [gpu, gpu + size), from the two sides'
    /// windows of that range instead of the whole table (about 18 % of a CPU core rebuilding and
    /// sorting it on every map and unmap). The addresses outside the range keep their place, so
    /// every piece Difference reports lies between two of its boundaries inside the range: those
    /// of the ranges Effective() returns, which with leases are where the address stops going on.
    std::vector<Change> Difference(const Window& before, const Window& after, u64 gpu,
                                   u64 size) const {
        const u64 end = gpu + size;
        std::vector<u64> boundaries{gpu, end};
        for (const Window* window : {&before, &after}) {
            const auto add = [&](u64 address) {
                if (address <= gpu || address >= end) {
                    return;
                }
                if (window->any_leases) {
                    const auto left = Lookup(*window, address - 1);
                    const auto right = Lookup(*window, address);
                    if (left ? right && *left + 1 == *right : !right) {
                        return;
                    }
                }
                boundaries.push_back(address);
            };
            for (const auto& range : window->mappings) {
                add(range.gpu);
                add(range.gpu + range.size);
            }
            if (window->any_leases) {
                for (const auto& range : window->leases) {
                    add(range.gpu);
                    add(range.gpu + range.size);
                }
            }
        }
        Sort(boundaries);
        std::vector<Change> changes;
        for (size_t i = 1; i < boundaries.size(); ++i) {
            const u64 start = boundaries[i - 1];
            const auto old_cpu = Lookup(before, start);
            const auto new_cpu = Lookup(after, start);
            if (old_cpu == new_cpu) {
                continue;
            }
            const bool native = new_cpu && !Lookup(after.mappings, start);
            const bool map = new_cpu.has_value();
            const u64 cpu = new_cpu.value_or(old_cpu.value_or(0));
            const u64 piece = boundaries[i] - start;
            if (!changes.empty() && changes.back().map == map && changes.back().native == native &&
                changes.back().range.gpu + changes.back().range.size == start &&
                changes.back().range.cpu + changes.back().range.size == cpu) {
                changes.back().range.size += piece;
            } else {
                changes.push_back({{start, cpu, piece}, map, native});
            }
        }
        return changes;
    }

    std::vector<Change> Changes(const Window& before, u64 gpu, u64 size,
                                const std::optional<std::vector<Range>>& full_before) const {
        auto changes = Difference(before, Capture(gpu, size), gpu, size);
        if (full_before) [[unlikely]] {
            static std::atomic<u64> checks{};
            static std::atomic<u64> mismatches{};
            const auto full = Difference(*full_before);
            const bool same = std::ranges::equal(changes, full, [](const Change& a, const Change& b) {
                return a.range.gpu == b.range.gpu && a.range.cpu == b.range.cpu &&
                       a.range.size == b.range.size && a.map == b.map && a.native == b.native;
            });
            const u64 n = checks.fetch_add(1, std::memory_order_relaxed) + 1;
            if (!same && mismatches.fetch_add(1, std::memory_order_relaxed) < 16) {
                LOG_ERROR(Service_NVDRV,
                          "GPU mapping delta mismatch at {:#x}+{:#x}: {} changes, whole table {}",
                          gpu, size, changes.size(), full.size());
                const std::array<const std::vector<Change>*, 2> lists{&changes, &full};
                for (const auto* list : lists) {
                    for (const auto& c : *list) {
                        LOG_ERROR(Service_NVDRV, "  {} gpu={:#x} cpu={:#x} size={:#x} map={} native={}",
                                  list == &changes ? "delta" : "whole", c.range.gpu, c.range.cpu,
                                  c.range.size, c.map, c.native);
                    }
                }
            }
            if ((n & 255) == 0 || n == 16) {
                LOG_INFO(Service_NVDRV, "GPU mapping delta verify: {} checks {} mismatches", n,
                         mismatches.load(std::memory_order_relaxed));
            }
        }
        return changes;
    }

    static bool Overlaps(u64 a, u64 size_a, u64 b, u64 size_b) {
        return a < b + size_b && b < a + size_a;
    }

    static void Sort(std::vector<u64>& boundaries) {
        std::ranges::sort(boundaries);
        boundaries.erase(std::unique(boundaries.begin(), boundaries.end()), boundaries.end());
    }

    std::optional<u64> Lookup(u64 gpu) const {
        if (const auto cpu = Lookup(mappings, gpu)) {
            return cpu;
        }
        for (const auto& [id, range] : leases) {
            if (gpu >= range.gpu && gpu - range.gpu < range.size) {
                return gpu;
            }
        }
        return std::nullopt;
    }

    static std::optional<u64> Lookup(const std::vector<Range>& ranges, u64 gpu) {
        auto it = std::upper_bound(ranges.begin(), ranges.end(), gpu,
                                   [](u64 address, const Range& range) {
            return address < range.gpu;
        });
        if (it == ranges.begin()) {
            return std::nullopt;
        }
        --it;
        if (gpu - it->gpu < it->size) {
            return it->cpu + (gpu - it->gpu);
        }
        return std::nullopt;
    }

    /// The changes from `before` (an Effective()) to now over the whole table: what the windowed
    /// Difference is checked against under EDEN_NX2_GPUMAP_VERIFY.
    std::vector<Change> Difference(const std::vector<Range>& before) const {
        const auto after = Effective();
        std::vector<u64> boundaries;
        for (const auto* ranges : {&before, &after}) {
            for (const auto& range : *ranges) {
                boundaries.push_back(range.gpu);
                boundaries.push_back(range.gpu + range.size);
            }
        }
        Sort(boundaries);
        std::vector<Change> changes;
        for (size_t i = 1; i < boundaries.size(); ++i) {
            const u64 start = boundaries[i - 1];
            const auto old_cpu = Lookup(before, start);
            const auto new_cpu = Lookup(after, start);
            if (old_cpu == new_cpu) {
                continue;
            }
            const bool native = new_cpu && !Lookup(mappings, start);
            const bool map = new_cpu.has_value();
            const u64 cpu = new_cpu.value_or(old_cpu.value_or(0));
            const u64 size = boundaries[i] - start;
            if (!changes.empty() && changes.back().map == map && changes.back().native == native &&
                changes.back().range.gpu + changes.back().range.size == start &&
                changes.back().range.cpu + changes.back().range.size == cpu) {
                changes.back().range.size += size;
            } else {
                changes.push_back({{start, cpu, size}, map, native});
            }
        }
        return changes;
    }

    void Trim(u64 gpu, u64 size) {
        const u64 end = gpu + size;
        const auto first = std::partition_point(mappings.begin(), mappings.end(),
                                                [&](const Range& range) {
            return range.gpu + range.size <= gpu;
        });
        auto last = first;
        while (last != mappings.end() && last->gpu < end) {
            ++last;
        }
        if (first == last) {
            return;
        }
        std::array<Range, 2> kept{};
        size_t count = 0;
        if (first->gpu < gpu) {
            kept[count++] = {first->gpu, first->cpu, gpu - first->gpu};
        }
        const Range& back = *(last - 1);
        if (back.gpu + back.size > end) {
            kept[count++] = {end, back.cpu + (end - back.gpu), back.gpu + back.size - end};
        }
        const auto position = mappings.erase(first, last);
        mappings.insert(position, kept.begin(), kept.begin() + count);
    }

    std::vector<Range> mappings;
    std::map<u64, Range> leases;
    u64 next_lease{1};
};

} // namespace Service::Nvidia::Devices
