// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <cstdlib>

#include "common/common_types.h"

// EDEN_NX2_PARAM_FLUSH_TRACE=1 (diagnostic): the DMA pusher logs each macro-parameter readback
// (words before and after the download), and the buffer cache logs every GPU-written mark that
// covers the latest flushed parameter address, with the dispatch that made it.
namespace VideoCommon::Nx2ParamWatch {

inline bool Enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("EDEN_NX2_PARAM_FLUSH_TRACE");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

/// Device address of the latest flushed macro parameter (0: none yet).
inline std::atomic<u64> watch_daddr{};

// EDEN_NX2_MARK_WATCH=<hexaddr>+<hexsize> (diagnostic): a fixed device address range, read once.
// The buffer cache logs every GPU-written mark over it (MarkWrittenBuffer) and every waited
// mapped readback of its pages (ReadBufferMapped), the latter at most 64 lines a second.
struct MarkWatchRange {
    u64 begin{};
    u64 end{}; ///< begin == end: off
};

inline const MarkWatchRange& MarkWatch() {
    static const MarkWatchRange range = [] {
        MarkWatchRange r{};
        const char* value = std::getenv("EDEN_NX2_MARK_WATCH");
        if (value == nullptr) {
            return r;
        }
        char* end = nullptr;
        const u64 addr = std::strtoull(value, &end, 16);
        const u64 size = end != nullptr && *end == '+' ? std::strtoull(end + 1, nullptr, 16) : 1;
        if (size != 0) {
            r = {.begin = addr, .end = addr + size};
        }
        return r;
    }();
    return range;
}

inline bool MarkWatchHits(u64 addr, u64 size) {
    const MarkWatchRange& r = MarkWatch();
    return r.begin != r.end && addr < r.end && r.begin < addr + size;
}

/// The latest mark over the watched range (buffer cache lock).
struct MarkWatchLast {
    u64 begin{};
    u64 size{};
    u64 tick{};
    u64 cs{};
    u32 stage{~0U};
};
inline MarkWatchLast mark_watch_last{};

} // namespace VideoCommon::Nx2ParamWatch
