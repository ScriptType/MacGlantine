// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once


#include <span>

#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"

namespace Vulkan {

/// The one door of an operation (step 4c, EDEN_NX2_BOOK=op): everything is bound, its pass has not begun, both cache locks are held.
/// It says what the operation uses, the book says what of it lacks bytes (nx2_coh_book_op.inc), and this carries them there by MOVE.
/// Memory's bytes go into buffer copies by the buffer cache's own upload ways and never end a pass; what MOVE has to bring does.
/// `ends_pass`: the operation ends an open pass itself. `pipeline`: whose proof says what it writes whole (Feed::Proofs); none: a clear.
/// `more`: views that are bound elsewhere. `own`: an operation outside the fabric (Feed::Operate).
/// It waits for nothing.
void OperateForBook(TextureCache& texture_cache, BufferCache& buffer_cache,
                    std::span<const VideoCommon::ImageViewInOut> views, bool draw, bool indexed, bool ends_pass = false, const void* pipeline = nullptr,
                    std::span<const VideoCommon::CohBook::Feed::OpView> more = {}, bool own = false);
/// A clear whose bytes can be named, before it is accepted: silent as a draw's outputs are (3.7l), if each of its targets (bit 8: depth) is the only holder of the
/// part it shows and lacks nothing. Else nothing is said here, and the acceptance names its bytes (C1). It brings nothing.
void ClearForBook(TextureCache& texture_cache, u32 targets);
/// ... of a copy of the game (Feed::CopyReads): what it reads. It ends an open pass itself.
void OperateCopyForBook(TextureCache& texture_cache, BufferCache& buffer_cache, std::span<const VideoCommon::CohBook::Feed::OpView> views);
/// Right behind the recorded operation, still under both locks.
void FinishForBook(TextureCache& texture_cache, BufferCache& buffer_cache);

} // namespace Vulkan

