// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <optional>
#include <vector>

#include "common/common_types.h"
#include "common/div_ceil.h"

namespace Service {

struct Nx2SparseRegion {
    static constexpr u64 BlockSize = 4ULL << 20;

    enum class Block : u8 { Empty, Backed, Failed, Pending };

    struct PendingBlock {
        u64 index;
        u64 generation;
        u64 size;
    };

    Nx2SparseRegion(u64 size_, u64 generation_)
        : size{size_}, blocks(Common::DivCeil(size, BlockSize)), generation{generation_} {}

    std::optional<PendingBlock> BeginBacking(u64 block) {
        if (tiles || block >= blocks.size() || blocks[block] != Block::Empty) {
            return std::nullopt;
        }
        blocks[block] = Block::Pending;
        return PendingBlock{block, generation, (std::min)(BlockSize, size - block * BlockSize)};
    }

    bool IsPending(const PendingBlock& pending) const {
        return generation == pending.generation && pending.index < blocks.size() &&
               blocks[pending.index] == Block::Pending;
    }

    /// Gives a pending block up without failing it (Empty again): the next write that needs it
    /// tries to back it again. Failed is permanent (pool exhausted).
    bool AbandonBacking(const PendingBlock& pending) {
        if (!IsPending(pending)) {
            return false;
        }
        blocks[pending.index] = Block::Empty;
        return true;
    }

    bool FinishBacking(const PendingBlock& pending, bool success) {
        if (!IsPending(pending)) {
            return false;
        }
        blocks[pending.index] = success ? Block::Backed : Block::Failed;
        return true;
    }

    /// The game maps tiles into the region itself (nx2:gpu 216): writes outside its tiles are
    /// dropped, as on the console, so it gets no more blocks, and the blocks it got before
    /// (written while no tile was mapped) go back: returns their indices. A backing in flight
    /// finds its block no longer pending and is freed by its backer.
    std::vector<u64> StartTiles(u64 page_size) {
        std::vector<u64> backed;
        tiles = true;
        tile_pages.assign(Common::DivCeil(size, page_size), false);
        ++generation;
        for (u64 block = 0; block < blocks.size(); ++block) {
            if (blocks[block] == Block::Backed) {
                backed.push_back(block);
            }
            if (blocks[block] != Block::Failed) {
                blocks[block] = Block::Empty;
            }
        }
        return backed;
    }

    /// Marks the pages of [offset, offset + bytes) mapped or unmapped by a tile; returns how many
    /// pages changed.
    u64 MarkTiles(u64 offset, u64 bytes, bool mapped, u64 page_size) {
        if (!tiles) {
            return 0;
        }
        u64 changed = 0;
        const u64 last = (std::min)(Common::DivCeil(offset + bytes, page_size),
                                    static_cast<u64>(tile_pages.size()));
        for (u64 page = offset / page_size; page < last; ++page) {
            if (tile_pages[page] != mapped) {
                tile_pages[page] = mapped;
                ++changed;
            }
        }
        return changed;
    }

    u64 size;
    std::vector<Block> blocks;
    bool warned{};
    bool tiles{}; ///< The game maps its own memory into the region (216): no blocks
    std::vector<bool> tile_pages;
    u64 generation;
};

} // namespace Service
