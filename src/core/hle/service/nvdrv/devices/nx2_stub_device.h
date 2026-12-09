// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <compare>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "common/logging.h"
#include "core/hle/service/nvdrv/devices/nvdevice.h"
#include "core/hle/service/nvdrv/devices/nx2_gpu_mapping_table.h"
#include "video_core/nx2.h"
#include "video_core/nx2_bind_diag.h"

namespace Service::Nvidia::Devices {

// Set once a Switch 2 NvRm has identified itself (0xD0-byte GetCharacteristics). Devices then
// answer ioctls they don't know with a logged, input-echoing success instead of NotImplemented.
inline std::atomic<bool> g_nx2_driver{false};

/// Nx2Diag: an ioctl answered with success that did nothing (keyed by device and ioctl).
inline void NoteFakeIoctl(std::string_view device, Ioctl command) {
    VideoCommon::Nx2Diag::NoteKey(
        VideoCommon::Nx2Diag::Counter::NvIoctlFakeSuccess,
        std::hash<std::string_view>{}(device) * 31 + command.raw,
        [&] { return fmt::format("{}:{:08x}", device, command.raw); });
}

inline NvResult Nx2UnknownIoctl(const char* device, Ioctl command, std::span<const u8> input,
                                std::span<u8> output) {
    NoteFakeIoctl(device, command);
    LOG_WARNING(Service_NVDRV, "(STUBBED) Switch 2 {} ioctl={:08X} group={:01X} command={:02X} in={:#x}",
                device, command.raw, command.group, command.cmd, input.size());
    std::fill(output.begin(), output.end(), u8{0});
    std::copy_n(input.begin(), std::min(input.size(), output.size()), output.begin());
    return NvResult::Success;
}

// GPU mappings a Switch 2 process made through nx2:gpu: CreateGpuAccessibleMemory (sub 101) maps
// the memory at GPU address == CPU address, and NormalMapGpuMemory4K (211) maps a memory handle at
// a chosen GPU address (also in sparse regions). Every nvhost-as-gpu address space applies each
// mapping, including ones made before the address space existed.
class Nx2GpuMemoryRegistry {
public:
    using Listener = std::function<void(u64 gpu_address, u64 cpu_address, u64 size)>;
    using UnmapListener = std::function<void(u64 gpu_address, u64 size)>;
    using ReleaseListener = std::function<void(u64 cpu_address, u64 size)>;
    /// A sparse region is created (true) or destroyed (false).
    using SparseListener = std::function<void(u64 gpu_address, u64 size, bool create)>;
    /// A block of a sparse region gets memory [cpu_address, +size).
    using BackListener = std::function<void(u64 gpu_address, u64 cpu_address, u64 size)>;
    using ReserveListener = std::function<void(u64 gpu_address, u64 size)>;
    /// A tile of a sparse region shows the memory at cpu_address, or nothing (0).
    using TileListener = std::function<void(u64 gpu_address, u64 cpu_address, u64 size)>;

    static Nx2GpuMemoryRegistry& Get() {
        static Nx2GpuMemoryRegistry registry;
        return registry;
    }

    // The listeners (nvhost_as_gpu) queue work for the GPU thread, which waits for room in a full
    // queue, and the GPU thread itself calls BackSparse. So every call works out the listener calls
    // a change needs under `mutex` and makes them after it is released: holding it across them
    // stopped Mario Kart World at its first load screen (a CPU core waiting for the queue under
    // it, the GPU thread waiting for it to back a sparse block). Calls from the game's side hold
    // `ordered` until their listener calls are made, so the address spaces see the changes in the
    // order they were made; BackSparse, which the GPU thread makes, does not wait for it.

    void Register(u64 address, u64 size) {
        MapAt(address, address, size);
    }

    /// Memory [address, +size) is destroyed (nx2:gpu 102). The mapping 101 made at its own
    /// address goes, and so does every other GPU range still mapped into the memory: the game
    /// reuses it as ordinary heap right after, and a draw through such a range read whatever the
    /// heap put there (upstream bcb37c49f7: an index buffer holding a heap header). Where such a
    /// range lay over a sparse region, the region's own memory shows again. `others` gets those
    /// ranges as (GPU address, size). EDEN_NX2_DESTROY_UNMAPS=0: they are reported but stay
    /// mapped, as before.
    void Unregister(u64 address, u64 size, std::vector<std::pair<u64, u64>>* others = nullptr) {
        static const bool unmap_others = [] {
            const char* const value = std::getenv("EDEN_NX2_DESTROY_UNMAPS");
            return value == nullptr || !Common::Nx2EnvOff(value);
        }();
        Ordered([&](Calls& todo) {
            if (!Nx2GpuMappingTable::Valid(address, size)) {
                return;
            }
            pending_releases.try_emplace(std::pair{address, size});
            if (!unmap_others) {
                // As before: what is mapped at the memory's own address.
                Apply(mappings.Unmap(address, size), todo);
            }
            // By backing, not by GPU address: a later map of other memory over the memory's own
            // address stays (only the mapping at GPU address == CPU address is the one 101 made).
            for (const auto& range : mappings.MappedInto(address, size)) {
                if (others != nullptr && range.gpu != range.cpu) {
                    others->emplace_back(range.gpu, range.size);
                }
                if (unmap_others) {
                    Apply(mappings.Unmap(range.gpu, range.size), todo);
                }
            }
            if (!unmap_others) {
                return;
            }
            // The sparse tiles 216 pointed at the memory are not among the mappings.
            const u64 end = address + size;
            for (auto& [start, region] : sparse_regions) {
                std::vector<std::pair<u64, SparseBacking>> kept;
                for (auto tile = region.tiles.begin(); tile != region.tiles.end();) {
                    const SparseBacking backing = tile->second;
                    const u64 first = (std::max)(backing.cpu, address);
                    const u64 last = (std::min)(backing.cpu + backing.size, end);
                    if (first >= last) {
                        ++tile;
                        continue;
                    }
                    const u64 gpu = tile->first + (first - backing.cpu);
                    if (backing.cpu < first) {
                        kept.push_back({tile->first, {backing.cpu, first - backing.cpu}});
                    }
                    if (last < backing.cpu + backing.size) {
                        kept.push_back({gpu + (last - first), {last, backing.cpu + backing.size - last}});
                    }
                    if (others != nullptr) {
                        others->emplace_back(gpu, last - first);
                    }
                    for (auto& [owner, listener] : listeners) {
                        if (listener.tile) {
                            todo.push_back([tile = listener.tile, gpu, bytes = last - first] {
                                tile(gpu, 0, bytes);
                            });
                        }
                    }
                    tile = region.tiles.erase(tile);
                }
                for (const auto& [gpu, backing] : kept) {
                    region.tiles.insert_or_assign(gpu, backing);
                }
            }
        });
    }

    void MapAt(u64 gpu_address, u64 cpu_address, u64 size) {
        Ordered([&](Calls& todo) {
            const auto update = mappings.Map(gpu_address, cpu_address, size);
            if (!update.success) {
                LOG_ERROR(Service_NVDRV, "Conflicting or invalid nx2 GPU mapping {:#x}+{:#x}",
                          gpu_address, size);
                return;
            }
            // Memory mapped over a sparse region is not zero: its blocks count as written before
            // the texture cache sees the new mapping (it clears images over unwritten blocks).
            Tegra::Nx2SparseMarkWritten(gpu_address, size);
            Apply(update, todo);
        });
    }

    /// Calls fn with the ordinary mappings intersecting [gpu_address, +size) as (gpu address,
    /// size) pairs, under the registry lock: a MapAt racing with it is either among them or runs
    /// after fn returned.
    template <typename Fn>
    void WithMappingsIn(u64 gpu_address, u64 size, Fn&& fn) {
        std::scoped_lock lk{mutex};
        std::vector<std::pair<u64, u64>> ranges;
        for (const auto& m : mappings.Effective()) {
            const u64 first = (std::max)(m.gpu, gpu_address);
            const u64 last = (std::min)(m.gpu + m.size, gpu_address + size);
            if (first < last) {
                ranges.emplace_back(first, last - first);
            }
        }
        fn(std::span<const std::pair<u64, u64>>{ranges});
    }

    /// Memory census: the parts of [gpu_address, +size) mapped sparse tiles cover, as
    /// {GPU address, the game memory's CPU address behind it, size} in address order.
    std::vector<std::array<u64, 3>> MappedTilesIn(u64 gpu_address, u64 size) {
        std::scoped_lock lk{mutex};
        const u64 end = gpu_address + size;
        std::vector<std::array<u64, 3>> ranges;
        auto region = sparse_regions.upper_bound(gpu_address);
        if (region != sparse_regions.begin()) {
            --region;
        }
        for (; region != sparse_regions.end() && region->first < end; ++region) {
            const auto& tiles = region->second.tiles;
            auto tile = tiles.upper_bound(gpu_address);
            if (tile != tiles.begin()) {
                --tile;
            }
            for (; tile != tiles.end() && tile->first < end; ++tile) {
                const u64 first = (std::max)(tile->first, gpu_address);
                const u64 last = (std::min)(tile->first + tile->second.size, end);
                if (first < last) {
                    ranges.push_back({first, tile->second.cpu + (first - tile->first), last - first});
                }
            }
        }
        return ranges;
    }

    std::optional<u64> AcquireNative(u64 address, u64 size) {
        std::optional<u64> lease;
        Ordered([&](Calls& todo) {
            if (!Nx2GpuMappingTable::Valid(address, size) || SparseOverlaps(address, size)) {
                return;
            }
            const auto update = mappings.Acquire(address, size);
            if (!update.success) {
                return;
            }
            Apply(update, todo);
            lease = update.lease;
        });
        return lease;
    }

    void ReleaseNative(u64 lease) {
        Ordered([&](Calls& todo) { Apply(mappings.Release(lease), todo); });
    }

    // NormalUnmapGpuMemory4K, or destroying the memory: the GPU range stops reaching it.
    void Unmap(u64 gpu_address, u64 size) {
        Ordered([&](Calls& todo) { Apply(mappings.Unmap(gpu_address, size), todo); });
    }

    // Backing memory [cpu_address, +size) is about to be freed (its GPU mappings are gone): each
    // address space drops its SMMU mapping of it, in GPU-thread order.
    void ReleaseBacking(u64 cpu_address, u64 size, std::function<void()> retired = {}) {
        Ordered([&](Calls& todo) {
            auto& callbacks = pending_releases[{cpu_address, size}];
            if (retired) {
                callbacks.push_back(std::move(retired));
            }
            DrainReleases(todo);
        });
    }

    // Sparse regions (nx2:gpu 214 with the sparse flag): the GPU range reaches device memory of its
    // own from the start, and each block gets memory when the GPU first writes it (BackSparse).
    // The GPU mapping never changes, so the texture cache doesn't rebuild the images over it as
    // blocks get memory; unbacked blocks read zero.
    bool CreateSparse(u64 gpu_address, u64 size) {
        bool created = false;
        Ordered([&](Calls& todo) {
            if (!Nx2GpuMappingTable::Valid(gpu_address, size) ||
                mappings.HasNativeOverlap(gpu_address, size) || SparseOverlaps(gpu_address, size)) {
                LOG_ERROR(Service_NVDRV, "Conflicting or invalid nx2 sparse mapping {:#x}+{:#x}",
                          gpu_address, size);
                return;
            }
            sparse_regions.emplace(gpu_address, SparseRegion{size, {}});
            for (auto& [owner, listener] : listeners) {
                if (listener.sparse) {
                    todo.push_back([sparse = listener.sparse, gpu_address, size] {
                        sparse(gpu_address, size, true);
                    });
                    MapOverlays(listener, gpu_address, size, todo);
                }
            }
            created = true;
        });
        return created;
    }

    bool DestroySparse(u64 gpu_address, u64 size) {
        bool destroyed = false;
        Ordered([&](Calls& todo) {
            const auto it = sparse_regions.find(gpu_address);
            if (it == sparse_regions.end() || it->second.size != size) {
                LOG_ERROR(Service_NVDRV, "Unknown nx2 sparse region {:#x}+{:#x}", gpu_address, size);
                return;
            }
            sparse_regions.erase(it);
            for (auto& [owner, listener] : listeners) {
                if (listener.sparse) {
                    todo.push_back([sparse = listener.sparse, gpu_address, size] {
                        sparse(gpu_address, size, false);
                    });
                }
            }
            Apply(mappings.Unmap(gpu_address, size), todo);
            destroyed = true;
        });
        return destroyed;
    }

    // nx2:gpu 216 (sparse map requests): the tile [gpu_address, +size) of a sparse region now
    // shows the process memory at cpu_address, the game's own memory (sub 101), or with
    // cpu_address 0 it is unmapped and reads zero. The GPU mapping stays as it is; only the
    // region's device pages change, in GPU-thread order. False: the range lies in no region.
    bool MapSparseTile(u64 gpu_address, u64 cpu_address, u64 size) {
        bool mapped = false;
        Ordered([&](Calls& todo) {
            auto it = sparse_regions.upper_bound(gpu_address);
            if (!Nx2GpuMappingTable::Valid(gpu_address, size) || it == sparse_regions.begin()) {
                return;
            }
            --it;
            auto& [start, region] = *it;
            if (gpu_address - start >= region.size || size > region.size - (gpu_address - start)) {
                return;
            }
            // What a later address space replays: the tiles as they are now.
            const u64 end = gpu_address + size;
            std::vector<std::pair<u64, SparseBacking>> kept;
            for (auto tile = region.tiles.begin(); tile != region.tiles.end();) {
                const u64 tile_start = tile->first;
                const u64 tile_end = tile_start + tile->second.size;
                if (tile_end <= gpu_address || tile_start >= end) {
                    ++tile;
                    continue;
                }
                if (tile_start < gpu_address) {
                    kept.push_back({tile_start, {tile->second.cpu, gpu_address - tile_start}});
                }
                if (tile_end > end) {
                    kept.push_back({end, {tile->second.cpu + (end - tile_start), tile_end - end}});
                }
                tile = region.tiles.erase(tile);
            }
            for (const auto& [address, backing] : kept) {
                region.tiles.insert_or_assign(address, backing);
            }
            // A block the tile covers has given its memory up (nx2:gpu released it first).
            std::erase_if(region.blocks, [&](const auto& block) {
                return block.first < end && gpu_address < block.first + block.second.size;
            });
            if (cpu_address != 0) {
                region.tiles.insert_or_assign(gpu_address, SparseBacking{cpu_address, size});
            }
            for (auto& [owner, listener] : listeners) {
                if (listener.tile) {
                    todo.push_back([tile = listener.tile, gpu_address, cpu_address, size] {
                        tile(gpu_address, cpu_address, size);
                    });
                }
            }
            mapped = true;
        });
        return mapped;
    }

    // Usually from the GPU thread (BackSparseWrite): not ordered, see above.
    void BackSparse(u64 gpu_address, u64 cpu_address, u64 size) {
        std::shared_lock running{calls};
        Calls todo;
        {
            std::scoped_lock lk{mutex};
            auto it = sparse_regions.upper_bound(gpu_address);
            if (!Nx2GpuMappingTable::Valid(gpu_address, size) ||
                !Nx2GpuMappingTable::Valid(cpu_address, size) || it == sparse_regions.begin()) {
                LOG_ERROR(Service_NVDRV, "Invalid nx2 sparse backing {:#x}+{:#x}", gpu_address, size);
                return;
            }
            --it;
            auto& [start, region] = *it;
            if (gpu_address - start >= region.size || size > region.size - (gpu_address - start)) {
                LOG_ERROR(Service_NVDRV, "nx2 sparse backing {:#x}+{:#x} outside its region",
                          gpu_address, size);
                return;
            }
            region.blocks.insert_or_assign(gpu_address, SparseBacking{cpu_address, size});
            for (auto& [owner, listener] : listeners) {
                if (!listener.back) {
                    continue;
                }
                if (!listener.ready) {
                    // Its AddListener replay may not have created the region in it yet: the
                    // replay hands the block over once it is done.
                    listener.deferred_backs.push_back({gpu_address, cpu_address, size});
                    continue;
                }
                todo.push_back([back = listener.back, gpu_address, cpu_address, size] {
                    back(gpu_address, cpu_address, size);
                });
            }
        }
        Run(todo);
    }

    // The new listener only gets BackSparse calls once its replay (sparse regions, their backed
    // blocks, mappings) has run: until then BackSparse, which is not ordered, parks blocks backed
    // meanwhile in deferred_backs, and they are handed over right after the replay. Otherwise a
    // block backed during the replay reached the address space before its region existed there
    // and was never mapped in it.
    void AddListener(const void* owner, Listener listener, UnmapListener unmap_listener,
                     ReleaseListener release_listener = {}, SparseListener sparse_listener = {},
                     BackListener back_listener = {}, ReserveListener reserve_listener = {},
                     TileListener tile_listener = {}) {
        std::scoped_lock order{ordered};
        std::shared_lock running{calls};
        Calls todo;
        {
            std::scoped_lock lk{mutex};
            const auto& added =
                listeners
                    .insert_or_assign(owner, Listeners{std::move(listener), std::move(unmap_listener),
                                                       std::move(release_listener),
                                                       std::move(sparse_listener),
                                                       std::move(back_listener),
                                                       std::move(reserve_listener),
                                                       std::move(tile_listener)})
                    .first->second;
            if (added.sparse) {
                for (const auto& [gpu_address, region] : sparse_regions) {
                    todo.push_back([sparse = added.sparse, gpu = gpu_address, size = region.size] {
                        sparse(gpu, size, true);
                    });
                    if (added.back) {
                        for (const auto& [block, backing] : region.blocks) {
                            todo.push_back([back = added.back, gpu = block, cpu = backing.cpu,
                                            bytes = backing.size] {
                                back(gpu, cpu, bytes);
                            });
                        }
                    }
                    if (added.tile) {
                        for (const auto& [tile, backing] : region.tiles) {
                            todo.push_back([map = added.tile, gpu = tile, cpu = backing.cpu,
                                            bytes = backing.size] { map(gpu, cpu, bytes); });
                        }
                    }
                }
            }
            for (const auto& m : mappings.Effective()) {
                todo.push_back([map = added.map, m] { map(m.gpu, m.cpu, m.size); });
            }
        }
        Run(todo);
        Calls deferred;
        {
            std::scoped_lock lk{mutex};
            if (const auto it = listeners.find(owner); it != listeners.end()) {
                auto& added = it->second;
                added.ready = true;
                for (const auto& [gpu, cpu, bytes] : added.deferred_backs) {
                    deferred.push_back([back = added.back, gpu, cpu, bytes] { back(gpu, cpu, bytes); });
                }
                added.deferred_backs.clear();
            }
        }
        Run(deferred);
    }

    void RemoveListener(const void* owner) {
        // `ordered` first: game-side calls hold `calls` shared across GPU-queue waits, so waiting
        // for `calls` exclusively while one runs would queue a writer that blocks the GPU thread's
        // BackSparse (std::shared_mutex may prefer writers) while the GPU thread is what that call
        // waits for. With `ordered` held, only BackSparse calls, which never wait for the GPU
        // queue, can still hold `calls`.
        std::scoped_lock order{ordered};
        {
            std::scoped_lock lk{mutex};
            listeners.erase(owner);
        }
        // Calls that took the owner's listener before it went: let them finish.
        std::unique_lock done{calls};
    }

    // A new emulation session starts: forget the previous game's mappings and device ranges (its
    // address spaces removed their listeners when they closed).
    void Reset() {
        {
            std::scoped_lock lk{device_mutex};
            device_ranges.clear();
            shared_ranges.clear();
        }
        std::scoped_lock order{ordered};
        std::scoped_lock lk{mutex};
        mappings.Reset();
        pending_releases.clear();
        sparse_regions.clear();
    }

    // Device (SMMU) range of a mapping outside the heap, shared by every address space of one
    // process: the caches key memory by device address, so a range per address space made
    // separate copies of the same memory, and presentation could read one the game never drew
    // into (upstream 68f8d96368). The first address space to map the range allocates it with
    // `allocate` (0: out of space); every call takes a reference.
    /// The shared range is [range_cpu, +range_size), which holds the asked range: an address
    /// space made later replays mappings that can be parts of a range an earlier one allocated
    /// whole. `device_address` is that of the asked range's start (0: out of space).
    struct SharedDeviceRange {
        u64 device_address;
        u64 range_cpu;
        u64 range_size;
    };
    SharedDeviceRange AcquireDeviceRange(size_t asid, u64 cpu_address, u64 size,
                                         const std::function<u64()>& allocate) {
        std::scoped_lock lk{device_mutex};
        // Ranges are keyed by (asid, start, size): the candidates start at or before the range.
        auto it = shared_ranges.upper_bound(SharedRangeKey{asid, cpu_address, ~u64{0}});
        while (it != shared_ranges.begin()) {
            --it;
            const auto& [key, range] = *it;
            if (key.asid != asid) {
                break;
            }
            if (cpu_address - key.cpu_address <= key.size &&
                size <= key.size - (cpu_address - key.cpu_address)) {
                ++it->second.references;
                Tegra::UpCensus::Add(Tegra::UpCensus::C::SharedRangeReuses);
                return {range.device_address + (cpu_address - key.cpu_address), key.cpu_address,
                        key.size};
            }
        }
        const u64 device_address = allocate();
        if (device_address != 0) {
            shared_ranges.emplace(SharedRangeKey{asid, cpu_address, size},
                                  SharedRange{device_address, 1});
        }
        return {device_address, cpu_address, size};
    }

    // Drops a reference. True for the last one: the caller frees the range.
    bool ReleaseDeviceRange(size_t asid, u64 cpu_address, u64 size) {
        std::scoped_lock lk{device_mutex};
        const auto it = shared_ranges.find(SharedRangeKey{asid, cpu_address, size});
        if (it == shared_ranges.end() || --it->second.references != 0) {
            return false;
        }
        shared_ranges.erase(it);
        return true;
    }

    // The process's session closed and its ASID can be reused: stop sharing its ranges.
    void ForgetDeviceRanges(size_t asid) {
        std::scoped_lock lk{device_mutex};
        std::erase_if(shared_ranges,
                      [asid](const auto& entry) { return entry.first.asid == asid; });
    }

    // Device (SMMU) address of a CPU range an address space mapped; used to present images.
    void RecordDeviceRange(u64 cpu_address, u64 size, u64 device_address) {
        std::scoped_lock lk{device_mutex};
        device_ranges[cpu_address] = {size, device_address};
    }

    std::optional<u64> DeviceAddressOf(u64 cpu_address) {
        std::scoped_lock lk{device_mutex};
        auto it = device_ranges.upper_bound(cpu_address);
        if (it == device_ranges.begin()) {
            return std::nullopt;
        }
        --it;
        const auto& [start, range] = *it;
        if (cpu_address - start >= range.first) {
            return std::nullopt;
        }
        return range.second + (cpu_address - start);
    }

private:
    /// Listener calls a change needs, made once `mutex` is released.
    using Calls = std::vector<std::function<void()>>;

    // Separate lock: listeners record ranges (RecordDeviceRange) while other calls hold `mutex`.
    std::mutex device_mutex;
    std::map<u64, std::pair<u64, u64>> device_ranges; // cpu start -> (size, device address)

    struct SharedRangeKey {
        size_t asid;
        u64 cpu_address;
        u64 size;
        auto operator<=>(const SharedRangeKey&) const = default;
    };
    struct SharedRange {
        u64 device_address;
        u32 references;
    };
    std::map<SharedRangeKey, SharedRange> shared_ranges; ///< Needs device_mutex

    struct Listeners {
        Listener map;
        UnmapListener unmap;
        ReleaseListener release;
        SparseListener sparse;
        BackListener back;
        ReserveListener reserve;
        TileListener tile;
        bool ready{}; ///< AddListener's replay has run: BackSparse calls it directly
        std::vector<std::tuple<u64, u64, u64>> deferred_backs; ///< Backed before then
    };

    struct SparseBacking {
        u64 cpu;
        u64 size;
    };

    struct SparseRegion {
        u64 size;
        std::map<u64, SparseBacking> blocks;
        std::map<u64, SparseBacking> tiles; ///< The game's memory 216 mapped, by GPU address
    };

    // A change from the game's side: `change` updates the state under `mutex` and adds the listener
    // calls it needs, which are made after `mutex`, in the order of the changes (`ordered`).
    template <class Change>
    void Ordered(Change&& change) {
        std::scoped_lock order{ordered};
        std::shared_lock running{calls};
        Calls todo;
        {
            std::scoped_lock lk{mutex};
            change(todo);
        }
        Run(todo);
    }

    static void Run(Calls& todo) {
        for (auto& call : todo) {
            call();
        }
    }

    bool SparseOverlaps(u64 gpu_address, u64 size) const {
        return std::ranges::any_of(sparse_regions, [&](const auto& entry) {
            const auto& [start, region] = entry;
            return gpu_address < start + region.size && start < gpu_address + size;
        });
    }

    // Needs `mutex`.
    void MapOverlays(const Listeners& listener, u64 gpu_address, u64 size, Calls& todo) {
        for (const auto& m : mappings.Effective()) {
            const u64 first = (std::max)(m.gpu, gpu_address);
            const u64 last = (std::min)(m.gpu + m.size, gpu_address + size);
            if (first < last) {
                todo.push_back([map = listener.map, first, cpu = m.cpu + (first - m.gpu), last] {
                    map(first, cpu, last - first);
                });
            }
        }
    }

    // Needs `mutex`.
    void Uncover(const Listeners& listener, u64 gpu_address, u64 size, Calls& todo) {
        const auto unmap = [&](u64 address, u64 bytes) {
            todo.push_back([call = listener.unmap, address, bytes] { call(address, bytes); });
        };
        if (!listener.reserve) {
            unmap(gpu_address, size);
            return;
        }
        const u64 end = gpu_address + size;
        u64 address = gpu_address;
        for (const auto& [start, region] : sparse_regions) {
            const u64 first = (std::max)(start, address);
            const u64 last = (std::min)(start + region.size, end);
            if (first >= last) {
                continue;
            }
            if (address < first) {
                unmap(address, first - address);
            }
            todo.push_back([reserve = listener.reserve, first, last] { reserve(first, last - first); });
            address = last;
        }
        if (address < end) {
            unmap(address, end - address);
        }
    }

    // Needs `mutex`.
    void Apply(const Nx2GpuMappingTable::Update& update, Calls& todo) {
        for (const auto& change : update.changes) {
            const auto& range = change.range;
            if (change.map && change.native) {
                pending_releases.try_emplace({range.cpu, range.size});
            }
            for (auto& [owner, listener] : listeners) {
                if (change.map) {
                    todo.push_back([map = listener.map, range] { map(range.gpu, range.cpu, range.size); });
                } else {
                    Uncover(listener, range.gpu, range.size, todo);
                }
            }
        }
        DrainReleases(todo);
    }

    // Needs `mutex`.
    void DrainReleases(Calls& todo) {
        std::erase_if(pending_releases, [&](auto& pending) {
            auto& [range, retired] = pending;
            const auto [cpu, size] = range;
            if (mappings.UsesBacking(cpu, size)) {
                return false;
            }
            {
                std::scoped_lock lk{device_mutex};
                std::erase_if(device_ranges, [&](const auto& entry) {
                    const auto& [start, backing] = entry;
                    return start < cpu + size && cpu < start + backing.first &&
                           !mappings.UsesBacking(start, backing.first);
                });
            }
            for (auto& [owner, listener] : listeners) {
                if (listener.release) {
                    todo.push_back([release = listener.release, address = cpu, bytes = size] {
                        release(address, bytes);
                    });
                }
            }
            for (auto& callback : retired) {
                todo.push_back(std::move(callback));
            }
            return true;
        });
    }

    std::mutex ordered; ///< Held by calls from the game's side until their listener calls are made
    std::shared_mutex calls; ///< Shared while listener calls run; RemoveListener waits for them
    std::mutex mutex;
    Nx2GpuMappingTable mappings;
    std::map<std::pair<u64, u64>, std::vector<std::function<void()>>> pending_releases;
    std::map<u64, SparseRegion> sparse_regions; ///< By GPU address
    std::map<const void*, Listeners> listeners;
};

// Device node that Switch 2 nvgpu drivers open but Switch 1 never had (e.g. /dev/nvhost-tsg-gpu).
// Every ioctl succeeds with a zeroed reply and is logged, so the driver's use of it shows up.
class nx2_stub_device final : public nvdevice {
public:
    explicit nx2_stub_device(Core::System& system_, std::string name_)
        : nvdevice{system_}, name{std::move(name_)} {}

    NvResult Ioctl1(DeviceFD fd, Ioctl command, std::span<const u8> input,
                    std::span<u8> output) override {
        return Stub(fd, command, input, output, {});
    }
    NvResult Ioctl2(DeviceFD fd, Ioctl command, std::span<const u8> input,
                    std::span<const u8> inline_input, std::span<u8> output) override {
        return Stub(fd, command, input, output, {});
    }
    NvResult Ioctl3(DeviceFD fd, Ioctl command, std::span<const u8> input, std::span<u8> output,
                    std::span<u8> inline_output) override {
        return Stub(fd, command, input, output, inline_output);
    }

    void OnOpen(NvCore::SessionId session_id, DeviceFD fd) override {
        LOG_WARNING(Service_NVDRV, "(STUBBED) {} opened as fd {}", name, fd);
    }
    void OnClose(DeviceFD fd) override {}

private:
    NvResult Stub(DeviceFD fd, Ioctl command, std::span<const u8> input, std::span<u8> output,
                  std::span<u8> inline_output) {
        LOG_WARNING(Service_NVDRV, "(STUBBED) {} fd={} ioctl={:08X} group={:01X} command={:02X} in={:#x}",
                    name, fd, command.raw, command.group, command.cmd, input.size());
        // Echo the input (in/out ioctls keep their fields), zero the rest.
        std::fill(output.begin(), output.end(), u8{0});
        std::copy_n(input.begin(), std::min(input.size(), output.size()), output.begin());
        std::fill(inline_output.begin(), inline_output.end(), u8{0});
        if (name == "/dev/nvhost-tsg-gpu") {
            // nvgpu TSG: subcontext create hands out a veid; bind/unbind/delete succeed; the SDK
            // probes the rest and must see them unsupported.
            if (command.raw == 0xc0105409 && output.size() >= 12) {
                const u32 veid = static_cast<u32>(std::countr_one(veid_mask));
                veid_mask |= u64{1} << (veid & 63);
                std::memcpy(output.data() + 8, &veid, sizeof(veid));
                return NvResult::Success;
            }
            if (command.raw == 0xc004540a && input.size() >= 4) {
                u32 veid{};
                std::memcpy(&veid, input.data(), sizeof(veid));
                veid_mask &= ~(u64{1} << (veid & 63));
                return NvResult::Success;
            }
            if (command.raw != 0xc0045401 && command.raw != 0xc0045402 &&
                command.raw != 0xc018540b) {
                return NvResult::NotImplemented;
            }
            // Bind, unbind, delete: success with no effect.
            VideoCommon::Nx2Diag::NoteKey(
                VideoCommon::Nx2Diag::Counter::TsgOperationFakeSuccess, command.raw,
                [&] { return fmt::format("{:08x}", command.raw); });
            return NvResult::Success;
        }
        NoteFakeIoctl(name, command);
        return NvResult::Success;
    }

    std::string name;
    u64 veid_mask{};
};

} // namespace Service::Nvidia::Devices
