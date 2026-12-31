// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>

#include "common/common_types.h"

/// In which order the 16 byte columns of a GOB lie in the running game's tiled pictures: one fact for the whole game.
/// A Switch 2 game that creates its graphics device with NVN flag 0x10000 keeps all of them in Switch 1 order. The library
/// then maps each memory pool a second time, with TEGRA_RAW, and its tiled pictures have addresses in that mapping only.
/// So the first such mapping declares it. A mapping without it says nothing: every pool has one, and it comes first.
///
/// One owner, one writer (Declare). Between two Resets it changes once at most, before the game is answered and so before it
/// can hand in work that names a tiled picture. A picture keeps the order it was made with (ImageInfo::native_tiling): its
/// loads, landings and moves never ask here again. Checked with a TLA+ model.
namespace Tegra::TileOrder {

enum class By : u8 { Map, SparseMap, AddressSpace, Count }; ///< nx2:gpu 211, 216, nvhost-as-gpu
enum class Use : u8 { Texture, Target, Dma, Blit, Upload, Present, Video, Count };

namespace detail {
inline std::atomic<bool> switch1{false};
}

/// The tiled pictures of the game are in Switch 1 order. (Of a Switch 1 program: MemoryManager::NativeOrder.)
[[nodiscard]] inline bool IsSwitch1() noexcept {
    return detail::switch1.load(std::memory_order_acquire);
}

/// A game starts: before its process runs.
void Reset() noexcept;
/// The game maps [gpu, +size); `raw`: its RawTextureMode, 0 or 1. Before it is answered.
void Declare(By by, u32 raw, u64 gpu, u64 size) noexcept;
/// The texture cache makes a tiled picture.
void TiledPicture(bool native) noexcept;
/// The game has ended.
void Report() noexcept;

#ifdef NX2_COH_DIAG
/// A tiled surface at `gpu` is taken in this order: compared with what its own mapping said.
void Check(Use use, u64 gpu, bool native) noexcept;
/// ... a picture of the screen or of a video, with the block format of its own description (1: Switch 2, 2: Switch 1).
void CheckFormat(Use use, u32 format, bool native) noexcept;
#else
inline void Check(Use, u64, bool) noexcept {}
inline void CheckFormat(Use, u32, bool) noexcept {}
#endif

} // namespace Tegra::TileOrder
