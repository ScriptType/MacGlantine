// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/common_types.h"

// EDEN_NX2_DEP_CENSUS=<file> (diagnostic, off by default; needs EDEN_NX2_DEP_EDGES=off, whose default full takes the machinery): once <file>
// exists (the perf trigger, the same file as KosmicKrisp's MESA_KK_STATS_SEQ_TRIGGER),
// the next ~12 presents of recorded GPU work are written to <file>.dep.jsonl, one
// line per operation in recording order: a render pass instance, or one command outside a pass
// (dispatch, copy, fill, clear, blit, resolve, query copy or reset). Each line holds the
// operation's tag and the resources it reads and writes: buffer byte ranges (with the provable
// reach of guessed storage buffer sizes, as the GPU census's barrier classes), image
// subresources (mip and layer ranges) and query slots. The worker thread hands each operation's
// tag to the driver (kk_seq_set_tag) right before its Vulkan command, so every encoder in KK's
// kkseq dump names the operations it holds; tools offline join the two and derive the data
// dependency edges between encoders. Nothing is changed: no barrier, no command, no state.
//
// Sources: the worker's vk::CommandBuffer calls (copies, clears, blits, query commands, vertex,
// index and indirect buffers, render pass begins and ends) and, for descriptors, the recording
// thread's captures (Scheduler::BeginDepCapture .. DepAttach for guest draws and dispatches,
// render pass attachments in Scheduler::BeginRenderPassImpl), carried to the worker by commands
// that touch no Vulkan state.
//
// The code is in nx2_dep_census_diag.inc (part of nx2_dep_edges.cpp, whose hooks and capture it
// uses). Here: the types only the diagnosis fills.
namespace VideoCommon::DepCensus {

/// EDEN_NX2_DEP_VERIFY: the census accesses of the command buffer so far, and per operation the
/// earlier operations it is ordered after through the edges handed on (a bit per tag).
struct Verify {
    struct Entry {
        u64 begin;
        u64 end;
        u32 layer_begin;
        u32 layer_end;
        u32 op;
        bool write;
    };
    std::unordered_map<u64, std::vector<Entry>> history; ///< by key and type
    std::vector<std::vector<u64>> after;
    std::vector<char> kinds; ///< per tag
    u32 sync = 0; ///< the last unknown operation: every later one waits for it

    void Reset() {
        history.clear();
        after.clear();
        kinds.clear();
        sync = 0;
    }
};

} // namespace VideoCommon::DepCensus
