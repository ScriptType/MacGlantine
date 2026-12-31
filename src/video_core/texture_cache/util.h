// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <optional>
#include <span>
#include <vector>
#include <boost/container/small_vector.hpp>

#include "common/common_types.h"
#include "common/scratch_buffer.h"

#include "video_core/nx2_coh_book_landing.h"
#include "video_core/nx2_coh_book_feed.h"
#include "video_core/nx2_entry_check.h"
#include "video_core/surface.h"
#include "video_core/texture_cache/image_base.h"
#include "video_core/texture_cache/types.h"
#include "video_core/textures/texture.h"

namespace Settings {
struct ResolutionScalingInfo;
}

namespace VideoCommon {

using Tegra::Texture::TICEntry;

using LevelArray = std::array<u32, MAX_MIP_LEVELS>;

struct OverlapResult {
    GPUVAddr gpu_addr;
    SubresourceExtent resources;
};

[[nodiscard]] u64 CalculateGuestSizeInBytes(const ImageInfo& info) noexcept;

/// The unswizzled bytes of the levels from `first_level` on.
[[nodiscard]] u64 CalculateUnswizzledSizeBytes(const ImageInfo& info,
                                               s32 first_level = 0) noexcept;

[[nodiscard]] u64 CalculateConvertedSizeBytes(const ImageInfo& info) noexcept;

/// 24-bit depth on a host without it: the game has integers in the low 24 bits, the host image floats. Every integer comes back as itself.
/// Out of 0 to 1 there is no integer: the nearest one, as the game's own format clamps.
[[nodiscard]] u32 Depth24FromFloat(float depth) noexcept;
[[nodiscard]] float FloatFromDepth24(u32 bits) noexcept;
/// The image is one of these. Its rows cross between host and game only in TextureCache::UploadGuestRows and in SwizzleImage; what lands leaves the
/// upper 8 bits of each texel as memory has them (BookLanding::LandBook, keep_x8). A copy of raw bytes is refused (DmaImageId, MOVE).
[[nodiscard]] bool HoldsDepth24(const ImageBase& image) noexcept;
/// Rows of such an image, in place. As integers their upper 8 bits are 0 and nobody's.
void Depth24FromFloats(std::span<u8> rows) noexcept;
void FloatsFromDepth24(std::span<u8> rows) noexcept;

/// Depth with stencil: the game has both in one texel (24-bit integers or a float), the host image in two planes. A staging buffer has all depth
/// as floats, then all stencils, five bytes a texel. SplitPlanes and JoinPlanes are the only crossing between the two forms: for every load
/// (TextureCache::UploadGuestRows), every landing (SwizzleImage) and every save (BookSaves). A copy of raw bytes is refused (DmaImageId).
[[nodiscard]] bool HoldsPlanes(VideoCore::Surface::PixelFormat format) noexcept;
/// The texels of the rows `copies` name, of all of them together.
[[nodiscard]] u64 PlaneTexels(VideoCore::Surface::PixelFormat format, std::span<const BufferImageCopy> copies) noexcept;
/// Where the planes have the texel that is at `offset` in the game's rows.
struct PlanePlace {
    u64 depth, stencil;
};
[[nodiscard]] PlanePlace PlaceInPlanes(VideoCore::Surface::PixelFormat format, u64 texels, u64 offset) noexcept;
/// The room `rows` bytes of the game's rows need in a staging buffer, in either form.
[[nodiscard]] u64 StagingBytes(VideoCore::Surface::PixelFormat format, u64 rows) noexcept;
/// The game's rows into planes, in place, and back.
void SplitPlanes(VideoCore::Surface::PixelFormat format, std::span<u8> staging, u64 texels);
[[nodiscard]] std::vector<u8> JoinPlanes(VideoCore::Surface::PixelFormat format, std::span<const u8> planes, u64 texels);

/// True if no 16-byte ASTC block in `data` decodes to alpha below 1.
[[nodiscard]] bool AstcDataLooksOpaque(std::span<const u8> data) noexcept;

[[nodiscard]] u32 CalculateLayerStride(const ImageInfo& info) noexcept;

[[nodiscard]] u32 CalculateLayerSize(const ImageInfo& info) noexcept;

[[nodiscard]] bool CohCopySpansSelfTest();
using CopySpans = boost::container::small_vector<std::pair<u64, u64>, 4>;
[[nodiscard]] CopySpans CohCopySpans(const ImageInfo& info, u64 base, u64 begin, u64 end,
                                     std::span<const ImageCopy> copies, bool block_units,
                                     s32 src_trim = 0);
/// Where a copy puts texels: `same`: at the very address the source has them, `other`: elsewhere in the target. The addresses are
/// those of `to_base`. Two images of unlike blocks can lie at one place and have a texel at different bytes.
struct CopyPlaces {
    CopySpans same, other;
};
[[nodiscard]] CopyPlaces CohCopyPlaces(const ImageInfo& from, u64 from_base, u64 from_size, s32 from_trim, const ImageInfo& to, u64 to_base, u64 to_size, s32 to_trim,
                                       std::span<const ImageCopy> copies, bool block_units);

[[nodiscard]] LevelArray CalculateMipLevelOffsets(const ImageInfo& info) noexcept;

[[nodiscard]] LevelArray CalculateMipLevelSizes(const ImageInfo& info) noexcept;

[[nodiscard]] boost::container::small_vector<u32, 16> CalculateSliceOffsets(const ImageInfo& info);

[[nodiscard]] boost::container::small_vector<SubresourceBase, 16> CalculateSliceSubresources(
    const ImageInfo& info);

[[nodiscard]] u32 CalculateLevelStrideAlignment(const ImageInfo& info, u32 level);

/// The stride alignment SwizzleImage and UnswizzleImage lay a level out with: from the image's
/// block, where CalculateLevelStrideAlignment takes the level's adjusted one. A GPU pass that
/// must give those functions' bytes takes this one.
[[nodiscard]] u32 CalculateSwizzleStrideAlignment(const ImageInfo& info, s32 level);

[[nodiscard]] VideoCore::Surface::PixelFormat PixelFormatFromTIC(
    const Tegra::Texture::TICEntry& config) noexcept;

[[nodiscard]] ImageViewType RenderTargetImageViewType(const ImageInfo& info) noexcept;

[[nodiscard]] boost::container::small_vector<ImageCopy, 16> MakeShrinkImageCopies(
    const ImageInfo& dst, const ImageInfo& src, SubresourceBase base, u32 up_scale = 1,
    u32 down_shift = 0);

[[nodiscard]] boost::container::small_vector<ImageCopy, 16> MakeReinterpretImageCopies(
    const ImageInfo& src, u32 up_scale = 1, u32 down_shift = 0);

[[nodiscard]] bool IsValidEntry(const Tegra::MemoryManager& gpu_memory, const TICEntry& config);

/// With `first_level` (block-linear images), only the levels from it on: `input` starts at that
/// level of the first layer, and the copies count levels from it (a host image that keeps only
/// those levels, ImageBase::host_level_offset).
[[nodiscard]] boost::container::small_vector<BufferImageCopy, 16> UnswizzleImage(
    Tegra::MemoryManager& gpu_memory, GPUVAddr gpu_addr, const ImageInfo& info,
    std::span<const u8> input, std::span<u8> output, s32 first_level = 0);

/// Unswizzles only the blocks of a 2D block-linear image that overlap `dirty_ranges` (sorted,
/// non-overlapping [begin, end) byte offsets from the image start) into `output`. Returns no copies
/// when the image layout is not one this handles; the caller then uploads the whole image.
[[nodiscard]] boost::container::small_vector<BufferImageCopy, 16> UnswizzleImageRows(
    Tegra::MemoryManager& gpu_memory, GPUVAddr gpu_addr, const ImageInfo& info,
    std::span<const std::pair<u64, u64>> dirty_ranges, std::vector<u8>& output);
/// The same into a scratch buffer (appended at its size()), for the texture cache's reused
/// upload buffer.
[[nodiscard]] boost::container::small_vector<BufferImageCopy, 16> UnswizzleImageRows(
    Tegra::MemoryManager& gpu_memory, GPUVAddr gpu_addr, const ImageInfo& info,
    std::span<const std::pair<u64, u64>> dirty_ranges, Common::ScratchBuffer<u8>& output);

/// One batch, in guest read order. The copy at the same index gives the exact output
/// span (including the padding of the last GOB), not just the visible image extent.
struct ImageRowPlan {
    struct Run {
        u64 offset;
        size_t bytes;
        u32 tiles;
        u32 rows;
        u32 block_height;
    };
    struct Layout {
        std::vector<Run> runs;
        u32 bpp_log2{};
        bool native{}; ///< GOB order the runs are unswizzled in (info.native_tiling)
        size_t bytes{};
        ~Layout();
    };
    // Destroy the layout out of line before the copy list, preserving the profiled loops'
    // existing copy-list cleanup on the normal and exceptional exits.
    boost::container::small_vector<BufferImageCopy, 16> copies;
    Layout layout;

    [[nodiscard]] size_t size() const noexcept { return layout.bytes; }
};

[[nodiscard]] ImageRowPlan PlanImageRows(Tegra::MemoryManager& gpu_memory, GPUVAddr gpu_addr,
                                         const ImageInfo& info,
                                         std::span<const std::pair<u64, u64>> dirty_ranges,
                                         bool in_setup, Common::ScratchBuffer<u8>& scratch);
void ExecuteImageRows(Tegra::MemoryManager& gpu_memory, GPUVAddr gpu_addr, const ImageRowPlan& plan,
                      const Common::ScratchBuffer<u8>& scratch, std::span<u8> output);

/// The block-linear layout of one level, as ImageRowRects and UnswizzleImageRows see it: the
/// level's bytes start at `offset` in a layer and are bands of `band_bytes`, each `band_px`
/// texels tall, made of blocks of `block_bytes` that are `block_px` texels wide, left to right.
struct LevelBands {
    u64 offset;
    u64 band_bytes;
    u32 block_bytes;
    u32 band_px;
    u32 block_px;
};

/// One LevelBands per guest level; empty when the layout is not one ImageRowRects handles.
[[nodiscard]] std::vector<LevelBands> ImageRowBands(const ImageInfo& info);

/// The guest bytes a host tile of an image is made of: [begin, end) offsets from the image
/// start that cover the blocks the tile's rectangle touches. `tile` is the tile size in texels,
/// `first_level` the guest level of host level 0, (x, y) the tile in host level `level`.
struct TileSpans {
    std::vector<LevelBands> bands;
    Extent2D tile;
    Extent3D size;
    u64 layer_stride;
    u32 first_level;

    [[nodiscard]] bool Span(u32 layer, u32 level, u32 x, u32 y, u64& begin,
                            u64& end) const noexcept;
    /// The same band by band: for each band the tile lies in, the blocks of its columns only
    /// (Span also covers what lies between them, which other tiles are made of).
    void BandSpans(u32 layer, u32 level, u32 x, u32 y, std::vector<std::pair<u64, u64>>& out) const;
};

/// The texel rectangles UnswizzleImageRows would upload for `ranges` (sorted, non-overlapping
/// [begin, end) byte offsets from the image start), without reading anything: one per run of
/// consecutive blocks in a band, in guest levels. Empty when the layout is not one it handles.
/// With `first_level`, levels below it are left out. With `inside`, only the blocks that lie
/// wholly in a range count, not every block a range touches.
[[nodiscard]] std::vector<ImageRect> ImageRowRects(const ImageInfo& info,
                                                   std::span<const std::pair<u64, u64>> ranges,
                                                   s32 first_level = 0, bool inside = false);

/// Rewrites `copies` (from UnswizzleImage) to the layout ConvertImage produces, without converting.
void ConvertedLayout(const ImageInfo& info, std::span<BufferImageCopy> copies);

void ConvertImage(std::span<const u8> input, const ImageInfo& info, std::span<u8> output,
                  std::span<BufferImageCopy> copies);

[[nodiscard]] boost::container::small_vector<BufferImageCopy, 16> FullDownloadCopies(
    const ImageInfo& info);

[[nodiscard]] Extent3D MipSize(Extent3D size, u32 level);

[[nodiscard]] Extent3D MipBlockSize(const ImageInfo& info, u32 level);

[[nodiscard]] boost::container::small_vector<SwizzleParameters, 16> FullUploadSwizzles(
    const ImageInfo& info);

/// Lands through `tickets`: one for the image's device range, or, with `pages`, one for each span of that list. Then the
/// list says where the bytes go, not the mapping of the moment. `refused`: takes the ranges of the image whose texels
/// guest memory has not got now, each in one layer (bytes something newer owns are there). `depth24`: `memory` is of an image that HoldsDepth24.
bool SwizzleImage(Tegra::MemoryManager& gpu_memory, GPUVAddr gpu_addr, const ImageInfo& info,
                  std::span<const BufferImageCopy> copies, std::span<const u8> memory,
                  Common::ScratchBuffer<u8>& tmp_buffer, std::span<const BookLanding::Ticket> tickets = {},
                  const ImagePages* pages = nullptr, std::vector<std::pair<u64, u64>>* refused = nullptr,
                  bool depth24 = false);

/// SwizzleImage's and UnswizzleImage's layout code with a span
/// in place of guest memory (the reference the GPU transfers are byte-tested against).
/// The host-layout texels `memory` of `copies` (as a download gives them) go into `guest`, the
/// image's guest bytes from its start. Bytes no texel covers (padding) are left as they are.
void SwizzleImageToSpan(const ImageInfo& info, std::span<const BufferImageCopy> copies,
                        std::span<const u8> memory, std::span<u8> guest, bool native_tiling);
/// The image's guest bytes `guest` go into host layout `output`; returns the copies an upload of
/// `output` takes. No guest memory is read (UnswizzleImage's pitch-linear path reads it).
[[nodiscard]] boost::container::small_vector<BufferImageCopy, 16> UnswizzleImageFromSpan(
    Tegra::MemoryManager& gpu_memory, const ImageInfo& info, std::span<const u8> guest,
    std::span<u8> output);

/// Whether an image scaled by the resolution setting is at most max_extent texels wide and tall
/// on the host (MSAA images have their sample grid in info.size).
[[nodiscard]] bool ScaledImageFits(const ImageInfo& info,
                                   const Settings::ResolutionScalingInfo& resolution,
                                   u32 max_extent) noexcept;

[[nodiscard]] bool IsBlockLinearSizeCompatible(const ImageInfo& new_info,
                                               const ImageInfo& overlap_info, u32 new_level,
                                               u32 overlap_level, bool strict_size) noexcept;

[[nodiscard]] bool IsPitchLinearSameSize(const ImageInfo& lhs, const ImageInfo& rhs,
                                         bool strict_size) noexcept;

[[nodiscard]] bool IsBlockLinearSizeCompatibleBPPRelaxed(const ImageInfo& lhs, const ImageInfo& rhs,
                                                         u32 lhs_level, u32 rhs_level) noexcept;

[[nodiscard]] std::optional<OverlapResult> ResolveOverlap(const ImageInfo& new_info,
                                                          GPUVAddr gpu_addr, const ImageBase& overlap,
                                                          bool strict_size, bool broken_views,
                                                          bool native_bgr);

[[nodiscard]] bool IsLayerStrideCompatible(const ImageInfo& lhs, const ImageInfo& rhs);

[[nodiscard]] std::optional<SubresourceBase> FindSubresource(const ImageInfo& candidate,
                                                             const ImageBase& image,
                                                             GPUVAddr candidate_addr,
                                                             RelaxedOptions options,
                                                             bool broken_views, bool native_bgr);

[[nodiscard]] bool IsSubresource(const ImageInfo& candidate, const ImageBase& image,
                                 GPUVAddr candidate_addr, RelaxedOptions options, bool broken_views,
                                 bool native_bgr);

[[nodiscard]] bool IsSubCopy(const ImageInfo& candidate, const ImageBase& image,
                             GPUVAddr candidate_addr);

void DeduceBlitImages(ImageInfo& dst_info, ImageInfo& src_info, const ImageBase* dst,
                      const ImageBase* src);

[[nodiscard]] u64 MapSizeBytes(const ImageBase& image);

} // namespace VideoCommon
