// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <span>

#include "video_core/nx2_coh_book_feed.h"

namespace VideoCommon {
struct ImageCopy;
struct ImageInfo;
}
namespace VideoCommon::CohBook::Feed {
/// A copy between two images as the texture cache sees it. Borrowed for the call.
struct BetweenImages {
    struct Side {
        u64 handle, begin, size, gpu;
        const ImageInfo& info;
        s32 trim;    ///< Levels its host image does not have
        bool listed; ///< Its memory is a list
    };
    Side from, to;
    std::span<const ImageCopy> copies;
    bool block_units;
    bool unplaced; ///< The target lies neither in one device range nor on a list: nobody can name its bytes
};
/// The book hears which bytes the copy carries, if they can be named (rule J).
void Copied(const BetweenImages& copy) noexcept;
} // namespace VideoCommon::CohBook::Feed
