// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>

#include "common/common_types.h"
#include "common/nx2_direct_hook.h"
#include "video_core/nx2_direct.h"

// legacycost census (EDEN_NX2_LC_MAPS=<path>): per contiguous
// device mapping (DeviceMemoryManager::Map), over the perf window, what the legacy storage route
// and its neighbours do there. At the window's end one JSON line per mapping with any activity
// goes to <path>: per-frame means of the fields below, class S and direct bytes at that time.
// Counts go to the mapping where the binding, sync or transfer starts; byte fields are split by
// the mappings their bytes fall in. Measurement only: a mutex per note.
namespace VideoCommon::LcMaps {

enum class Field : u8 {
    LegGfxRo,   ///< legacy storage bindings at the host bind: graphics read-only
    LegGfxRw,   ///< ... graphics written
    LegCsRo,    ///< ... compute read-only
    LegCsRw,    ///< ... compute written
    DirGfx,     ///< direct storage bindings, graphics
    DirCs,      ///< ... compute
    DirWrBytes, ///< ... written ones' span bytes
    SyncSsbo,   ///< SynchronizeBuffer calls of storage bindings
    SyncUbo,    ///< ... of non-storage consumers: uniform buffers
    SyncVertex, ///< ... vertex buffers
    SyncIndex,  ///< ... index buffers
    SyncTexBuf, ///< ... texel buffers
    SyncOther,  ///< ... any other site (inline, indirect, DMA, multi-range, joins, ...)
    UpN,        ///< store transfers: buffer uploads from guest memory (SynchronizeBuffer)
    UpBytes,    ///< ... bytes
    DirtyBytes, ///< CPU-modified page bytes the syncs' page passes found
    DlN,        ///< read transfers: buffer downloads into guest memory
    DlBytes,    ///< ... bytes
    GpuWrBytes, ///< legacy GPU-written bytes (MarkWrittenBuffer)
    Count,
};

inline constexpr const char* field_names[static_cast<size_t>(Field::Count)] = {
    "leg_gfx_ro", "leg_gfx_rw", "leg_cs_ro", "leg_cs_rw", "dir_gfx",  "dir_cs",  "dir_wr_bytes",
    "sync_ssbo",  "sync_ubo",   "sync_vtx",  "sync_idx",  "sync_tex", "sync_other",
    "up_n",       "up_bytes",   "dirty_bytes", "dl_n",    "dl_bytes", "gpu_wr_bytes",
};

struct Mapping {
    u64 size{};
    bool live{};
    u64 values[static_cast<size_t>(Field::Count)]{};
};

struct State {
    std::mutex mutex;
    std::map<u64, Mapping> mappings; ///< by device address, kept after an unmap (rows)
    std::map<u64, u64> live;         ///< live mappings: begin -> end (lookups)
    bool active{};
};

inline State& Get() {
    static State state;
    return state;
}

inline const char* Path() {
    static const char* const path = std::getenv("EDEN_NX2_LC_MAPS");
    return path;
}

inline bool On() {
    static const bool on = Path() != nullptr && Path()[0] != '\0';
    return on;
}

/// Under the mutex: removes [begin, end) from the live index (an interval it cuts keeps its
/// other parts, under its own base).
inline void CutLive(State& state, u64 begin, u64 end) {
    auto it = state.live.upper_bound(begin);
    if (it != state.live.begin()) {
        --it;
    }
    while (it != state.live.end() && it->first < end) {
        const u64 first = it->first;
        const u64 last = it->second;
        if (last <= begin) {
            ++it;
            continue;
        }
        it = state.live.erase(it);
        if (first < begin) {
            state.live.emplace(first, begin);
            state.mappings[first].size = begin - first;
        }
        if (end < last) {
            state.live.emplace(end, last);
            state.mappings[end].size = last - end;
            state.mappings[end].live = true;
        }
        if (first >= begin && last <= end) {
            state.mappings[first].live = false;
        }
    }
}

inline void MapNote(u64 address, u64 size, bool mapped) {
    State& state = Get();
    std::scoped_lock lock{state.mutex};
    CutLive(state, address, address + size);
    if (mapped) {
        state.live.emplace(address, address + size);
        Mapping& mapping = state.mappings[address];
        mapping.size = size;
        mapping.live = true;
    }
}

/// From the buffer cache's construction (before the guest maps GPU memory).
inline void Install() {
    if (On()) {
        Common::Nx2Direct::g_device_map_note.store(&MapNote, std::memory_order_release);
    }
}

/// Under the mutex: the row of device address `address` and the end of what it covers there (a
/// live mapping; else the address's own 2 MiB block up to the next live mapping, as a row of
/// size 0 under an odd key).
inline std::pair<Mapping*, u64> Row(State& state, u64 address) {
    auto it = state.live.upper_bound(address);
    const u64 next = it != state.live.end() ? it->first : ~u64{0};
    if (it != state.live.begin()) {
        --it;
        if (address < it->second) {
            return {&state.mappings[it->first], it->second};
        }
    }
    constexpr u64 BLOCK = u64{1} << 21;
    const u64 block = address & ~(BLOCK - 1);
    return {&state.mappings[block | 1], (std::min)(block + BLOCK, next)};
}

/// Adds `amount` to `field` of the row holding device address `address` (counts: by where the
/// thing starts).
inline void Note(u64 address, Field field, u64 amount = 1) {
    if (!On()) [[likely]] {
        return;
    }
    State& state = Get();
    std::scoped_lock lock{state.mutex};
    if (!state.active) {
        return;
    }
    Row(state, address).first->values[static_cast<size_t>(field)] += amount;
}

/// Adds the bytes of [address, address + size) to `field`, split by the rows they fall in.
inline void NoteBytes(u64 address, u64 size, Field field) {
    if (!On()) [[likely]] {
        return;
    }
    State& state = Get();
    std::scoped_lock lock{state.mutex};
    if (!state.active) {
        return;
    }
    const u64 end = address + size;
    while (address < end) {
        const auto [row, row_end] = Row(state, address);
        const u64 stop = (std::min)(end, row_end);
        row->values[static_cast<size_t>(field)] += stop - address;
        address = stop;
    }
}

/// The perf window began: counts start from 0.
inline void Begin() {
    if (!On()) {
        return;
    }
    State& state = Get();
    std::scoped_lock lock{state.mutex};
    for (auto& [address, mapping] : state.mappings) {
        std::fill(std::begin(mapping.values), std::end(mapping.values), u64{0});
    }
    state.active = true;
}

/// The perf window of `frames` frames ended: the JSON lines.
inline void End(u64 frames) {
    if (!On()) {
        return;
    }
    State& state = Get();
    std::scoped_lock lock{state.mutex};
    if (!state.active) {
        return;
    }
    state.active = false;
    std::FILE* const file = std::fopen(Path(), "w");
    if (file == nullptr) {
        return;
    }
    const double per = frames != 0 ? 1.0 / static_cast<double>(frames) : 0.0;
    for (const auto& [address, mapping] : state.mappings) {
        bool any = false;
        for (const u64 value : mapping.values) {
            any |= value != 0;
        }
        if (!any) {
            continue;
        }
        const bool block = (address & 1) != 0;
        const u64 base = address & ~u64{1};
        const u64 size = block ? (u64{1} << 21) : mapping.size;
        const u64 s_bytes =
            mapping.live || block ? Nx2Direct::Pages::DemotedBytes(base, size) : 0;
        const u64 direct_bytes =
            mapping.live || block ? Nx2Direct::Pages::DirectBytes(base, size) : 0;
        std::fprintf(file,
                     "{\"da\":\"0x%llx\",\"size\":%llu,\"mapped\":%s,\"live\":%s,\"s_bytes\":%llu,"
                     "\"direct_bytes\":%llu,\"frames\":%llu",
                     static_cast<unsigned long long>(base), static_cast<unsigned long long>(size),
                     block ? "false" : "true", mapping.live ? "true" : "false",
                     static_cast<unsigned long long>(s_bytes),
                     static_cast<unsigned long long>(direct_bytes),
                     static_cast<unsigned long long>(frames));
        for (size_t i = 0; i < static_cast<size_t>(Field::Count); ++i) {
            std::fprintf(file, ",\"%s\":%.2f", field_names[i],
                         static_cast<double>(mapping.values[i]) * per);
        }
        std::fputs("}\n", file);
    }
    std::fclose(file);
}

} // namespace VideoCommon::LcMaps
