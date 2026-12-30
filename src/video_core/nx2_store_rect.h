// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <span>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "common/scratch_buffer.h"
#include "core/guest_memory.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/nx2_store_short.h"

/// A copy by software into part of a surface. Only the bytes it writes go to guest memory: the rest is neither read nor written back, so a store of
/// the game beside them, made meanwhile, stays (as with a span in place), and the price is that of the part, not of the surface.
namespace VideoCommon::StoreRect {

/// Offset in the surface, size. In the order they are stored.
using Runs = std::vector<std::pair<u32, u32>>;

/// `rows` rows of `bytes`, one each `pitch`, from `first` on, as far as they lie in `size`; behind the runs already named. Each byte once, also where a row
/// is longer than the pitch: the store happens after the whole copy, so it brings the last one's.
inline void Rows(Runs& runs, u64 first, u64 pitch, u64 bytes, u64 rows, u64 size) {
    for (u64 at = first; rows != 0 && at < size; at += pitch, --rows) {
        const u64 named = runs.empty() ? 0 : u64{runs.back().first} + runs.back().second;
        const u64 begin = (std::max)(at, named), end = (std::min)(at + bytes, size);
        if (begin >= end) {
            continue;
        }
        if (begin == named && !runs.empty()) {
            runs.back().second += static_cast<u32>(end - begin);
        } else {
            runs.emplace_back(static_cast<u32>(begin), static_cast<u32>(end - begin));
        }
    }
}

/// `name(runs)`: what the copy writes of [dest, dest + size). `fill(span)` carries it out in a surface of its own, whose other bytes are anything.
/// `Flags`: of the span in place, for that way and the modes without stores by page. Safe: what the chip still has of the surface comes to memory first, all of it: an
/// image that cannot take a part from memory loads the whole.
/// `by_pieces`: `name` can name it (HasRuns). Else the whole surface is read, changed and written back.
template <Core::Memory::GuestMemoryFlags Flags, class M, class Name, class Fill>
void Store(M& memory, u64 dest, std::size_t size, bool by_pieces, Common::ScratchBuffer<u8>& scratch, Name&& name, Fill&& fill) {
    if (!M::WritesByPage() || !by_pieces) {
        Core::Memory::GuestMemoryScoped<M, u8, Flags> in_place(memory, dest, size, &scratch);
        fill(std::span<u8>{in_place.data(), in_place.size()});
        return;
    }
    static thread_local Runs runs;
    static thread_local std::vector<StoreShort::Block> blocks;
    runs.clear();
    blocks.clear();
    name(runs);
    if (runs.empty()) {
        return;
    }
    scratch.resize_destructive(size);
    fill(std::span<u8>{scratch.data(), size});

    constexpr u64 Page = 4096;
    u64 written = 0;
    for (const auto& [offset, named] : runs) {
        const u32 bytes = offset < size ? static_cast<u32>((std::min<std::size_t>)(named, size - offset)) : 0; // (what lies outside the surface was not copied)
        written += bytes;
        for (u32 at = 0; at < bytes;) { // (one store lies in one page)
            const u64 begin = dest + offset + at;
            const u32 part = static_cast<u32>((std::min<u64>)(bytes - at, Page - begin % Page));
            blocks.push_back({begin, scratch.data() + offset + at, part});
            at += part;
        }
    }
    if constexpr ((Flags & Core::Memory::GuestMemoryFlags::Safe) != 0) {
        memory.FlushRegion(dest, size);
    }
    Nx2Perf::Add(Nx2Perf::Counter::RectStores);
    Nx2Perf::Add(Nx2Perf::Counter::RectStoreBytes, written);
    Nx2Perf::Add(Nx2Perf::Counter::RectSurfaceBytes, size);
    typename M::StorePages pages{};
    for (std::span<const StoreShort::Block> left{blocks}; !left.empty();) {
        // Not one scope over all: the waits for the chip lie inside, and a transfer to the game copies nothing back meanwhile.
        const Core::Memory::BackingWriteScope backing_write;
        const auto next = left.first((std::min<std::size_t>)(left.size(), 64));
        memory.WriteBlocks(next, pages);
        left = left.subspan(next.size());
    }
}

} // namespace VideoCommon::StoreRect
