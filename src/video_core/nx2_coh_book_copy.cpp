// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "video_core/nx2_coh_book_copy.h"
#include "video_core/surface.h"
#include "video_core/texture_cache/image_info.h"
#include "video_core/texture_cache/types.h"
#include "video_core/texture_cache/util.h"

namespace VideoCommon::CohBook::Feed {
void Copied(const BetweenImages& copy) noexcept {
    using VideoCore::Surface::GetFormatType;
    const ImageInfo &from = copy.from.info, &to = copy.to.info;
    const bool converts = from.astc_opaque != to.astc_opaque || from.num_samples != to.num_samples || GetFormatType(from.format) != GetFormatType(to.format);
    const bool listed = copy.from.listed || copy.to.listed;
    const u64 lo = (std::max)(copy.from.begin, copy.to.begin), hi = (std::min)(copy.from.begin + copy.from.size, copy.to.begin + copy.to.size);
    if (converts && !listed && lo < hi) { // (J: it wrote nowhere but where both lie. A conversion is not an alias transfer)
        const std::pair<u64, u64> both{lo, hi};
        return ImageCopied(copy.from.handle, copy.to.handle, {&both, 1}, {}, std::nullopt, true);
    }
    if (converts || copy.unplaced || (!listed && lo >= hi)) return ImageCopied(copy.from.handle, copy.to.handle, {});
    // For a list only the GPU addresses describe the geometry. The feed checks the physical
    // places independently. A hole in the trailing padding says nothing about the copied slice.
    const CopyPlaces places = CohCopyPlaces(from, listed ? copy.from.gpu : copy.from.begin, copy.from.size, copy.from.trim, to, listed ? copy.to.gpu : copy.to.begin,
                                            copy.to.size, copy.to.trim, copy.copies, copy.block_units);
    ImageCopied(copy.from.handle, copy.to.handle, {places.same.data(), places.same.size()}, {places.other.data(), places.other.size()},
                listed ? std::optional{std::pair{copy.from.gpu, copy.to.gpu}} : std::nullopt);
}
} // namespace VideoCommon::CohBook::Feed
