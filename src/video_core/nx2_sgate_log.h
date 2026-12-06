// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <compare>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <mutex>
#include <vector>

#include <fmt/format.h>

#include "common/common_types.h"
#include "video_core/nx2_perf_counters.h"

// EDEN_NX2_SGATE_LOG=1 (diagnosis, default off; needs the perf window, EDEN_NX2_PERF_TRIGGER):
// one JSON line per `nx2perf frame` line on stderr, written right after it:
//   {"t":"sgate","p":<present>,"ab":<phase>,"fb":[...],"null":[...]}
// fb: every read-only storage binding counted in s_gate_fallback (TryDirectStorage), null: every
// storage binding StorageBufferBinding returned null for. Entry: [shader hash (hex), stage
// (5: compute), binding index, GPU address (hex), size, written 0|1], sorted.
namespace VideoCommon::Nx2SGateLog {

struct Entry {
    u64 hash;
    u32 stage;
    u32 index;
    u64 gpu_addr;
    u64 size;
    u32 written;
    auto operator<=>(const Entry&) const = default;
};

enum List : u32 { Fallback, Null };

inline bool On() {
    static const bool on = [] {
        const char* value = std::getenv("EDEN_NX2_SGATE_LOG");
        return value != nullptr && value[0] == '1';
    }();
    return on;
}

struct State {
    std::mutex mutex;
    std::array<std::vector<Entry>, 2> lists;
};

inline State& Get() {
    static State state;
    return state;
}

/// Any thread: notes a binding for the frame in progress (inside the perf window only).
inline void Note(List list, u64 hash, u32 stage, u32 index, u64 gpu_addr, u64 size,
                 bool written) {
    if (Nx2Perf::window_begin_ns.load(std::memory_order_acquire) == 0 ||
        Nx2Perf::window_end_ns.load(std::memory_order_acquire) != 0) {
        return;
    }
    State& state = Get();
    std::scoped_lock lock{state.mutex};
    state.lists[list].push_back({hash, stage, index, gpu_addr, size, written ? 1U : 0U});
}

/// Present thread, after the frame's `nx2perf frame` line: writes the frame's line, starts over.
inline void Frame(u64 present, u32 ab) {
    std::array<std::vector<Entry>, 2> lists;
    {
        State& state = Get();
        std::scoped_lock lock{state.mutex};
        lists.swap(state.lists);
    }
    fmt::memory_buffer line;
    fmt::format_to(std::back_inserter(line), "{{\"t\":\"sgate\",\"p\":{},\"ab\":{}", present, ab);
    for (u32 i = 0; i < 2; ++i) {
        std::ranges::sort(lists[i]);
        fmt::format_to(std::back_inserter(line), ",\"{}\":[", i == Fallback ? "fb" : "null");
        for (size_t j = 0; j < lists[i].size(); ++j) {
            const Entry& e = lists[i][j];
            fmt::format_to(std::back_inserter(line), "{}[\"{:016x}\",{},{},\"{:#x}\",{},{}]",
                           j == 0 ? "" : ",", e.hash, e.stage, e.index, e.gpu_addr, e.size,
                           e.written);
        }
        line.push_back(']');
    }
    line.push_back('}');
    line.push_back('\n');
    std::fwrite(line.data(), 1, line.size(), stderr);
}

} // namespace VideoCommon::Nx2SGateLog
