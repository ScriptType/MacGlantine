// SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-FileCopyrightText: Ryujinx Team and Contributors
// SPDX-License-Identifier: GPL-2.0-or-later AND MIT

// This files contains code from Ryujinx
// A copy of the code can be obtained from https://github.com/Ryujinx/Ryujinx
// The sections using code from Ryujinx are marked with a link to the original version

#include <algorithm>
#include <array>
#include <cstring>
#include <numeric>
#include <optional>
#include <span>
#include <vector>

#include "common/alignment.h"
#include "common/assert.h"
#include "common/bit_util.h"
#include "common/common_types.h"
#include "common/div_ceil.h"
#include "common/nx2_direct_hook.h"
#include "common/scratch_buffer.h"
#include "common/settings.h"
#include "video_core/compatible_formats.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/guest_memory.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2_coh_book_feed.h"
#include "video_core/nx2_gate_diag.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/surface.h"
#include "video_core/texture_cache/decode_bc.h"
#include "video_core/texture_cache/format_lookup_table.h"
#include "video_core/texture_cache/formatter.h"
#include "video_core/texture_cache/image_info.h"
#include "video_core/texture_cache/samples_helper.h"
#include "video_core/nx2_ubo_tags.h"
#include "video_core/texture_cache/util.h"
#include "video_core/textures/astc.h"
#include "video_core/textures/bcn.h"
#include "video_core/textures/decoders.h"

namespace VideoCommon {

namespace {

using Tegra::Texture::GOB_SIZE;
using Tegra::Texture::GOB_SIZE_SHIFT;
using Tegra::Texture::GOB_SIZE_X;
using Tegra::Texture::GOB_SIZE_X_SHIFT;
using Tegra::Texture::GOB_SIZE_Y;
using Tegra::Texture::GOB_SIZE_Y_SHIFT;
using Tegra::Texture::GOB_SIZE_Z;
using Tegra::Texture::GOB_SIZE_Z_SHIFT;
using Tegra::Texture::MsaaMode;
using Tegra::Texture::SwizzleTexture;
using Tegra::Texture::TextureFormat;
using Tegra::Texture::TextureType;
using Tegra::Texture::TICEntry;
using Tegra::Texture::UnswizzleTexture;
using VideoCore::Surface::BytesPerBlock;
using VideoCore::Surface::DefaultBlockHeight;
using VideoCore::Surface::DefaultBlockWidth;
using VideoCore::Surface::IsCopyCompatible;
using VideoCore::Surface::IsPixelFormatASTC;
using VideoCore::Surface::IsViewCompatible;
using VideoCore::Surface::PixelFormatFromDepthFormat;
using VideoCore::Surface::PixelFormatFromRenderTargetFormat;
using VideoCore::Surface::SurfaceType;

struct LevelInfo {
    Extent3D size;
    Extent3D block;
    Extent2D tile_size;
    u32 bpp_log2;
    u32 tile_width_spacing;
    u32 num_levels;
};

[[nodiscard]] constexpr u32 AdjustTileSize(u32 shift, u32 unit_factor, u32 dimension) {
    if (shift == 0) {
        return 0;
    }
    u32 x = unit_factor << (shift - 1);
    if (x >= dimension) {
        while (--shift) {
            x >>= 1;
            if (x < dimension) {
                break;
            }
        }
    }
    return shift;
}

[[nodiscard]] constexpr u32 AdjustMipSize(u32 size, u32 level) {
    return std::max<u32>(size >> level, 1);
}

[[nodiscard]] constexpr Extent3D AdjustMipSize(Extent3D size, s32 level) {
    return Extent3D{
        .width = AdjustMipSize(size.width, level),
        .height = AdjustMipSize(size.height, level),
        .depth = AdjustMipSize(size.depth, level),
    };
}

[[nodiscard]] Extent3D AdjustSamplesSize(Extent3D size, s32 num_samples) {
    const auto [samples_x, samples_y] = SamplesLog2(num_samples);
    return Extent3D{
        .width = size.width >> samples_x,
        .height = size.height >> samples_y,
        .depth = size.depth,
    };
}

template <u32 GOB_EXTENT>
[[nodiscard]] constexpr u32 AdjustMipBlockSize(u32 num_tiles, u32 block_size, u32 level) {
    do {
        while (block_size > 0 && num_tiles <= (1U << (block_size - 1)) * GOB_EXTENT) {
            --block_size;
        }
    } while (level--);
    return block_size;
}

[[nodiscard]] constexpr Extent3D AdjustMipBlockSize(Extent3D num_tiles, Extent3D block_size,
                                                    u32 level, u32 num_levels) {
    return {
        .width = AdjustMipBlockSize<GOB_SIZE_X>(num_tiles.width, block_size.width, level),
        .height = AdjustMipBlockSize<GOB_SIZE_Y>(num_tiles.height, block_size.height, level),
        .depth = level == 0 && num_levels == 1
                     ? block_size.depth
                     : AdjustMipBlockSize<GOB_SIZE_Z>(num_tiles.depth, block_size.depth, level),
    };
}

[[nodiscard]] constexpr Extent3D AdjustTileSize(Extent3D size, Extent2D tile_size) {
    return {
        .width = Common::DivCeil(size.width, tile_size.width),
        .height = Common::DivCeil(size.height, tile_size.height),
        .depth = size.depth,
    };
}

[[nodiscard]] constexpr u32 BytesPerBlockLog2(u32 bytes_per_block) {
    return std::countl_zero(bytes_per_block) ^ 0x1F;
}

[[nodiscard]] constexpr u32 BytesPerBlockLog2(PixelFormat format) {
    return BytesPerBlockLog2(BytesPerBlock(format));
}

[[nodiscard]] constexpr u32 NumBlocks(Extent3D size, Extent2D tile_size) {
    const Extent3D num_blocks = AdjustTileSize(size, tile_size);
    return num_blocks.width * num_blocks.height * num_blocks.depth;
}

[[nodiscard]] constexpr u32 AdjustSize(u32 size, u32 level, u32 block_size) {
    return Common::DivCeil(AdjustMipSize(size, level), block_size);
}

[[nodiscard]] constexpr Extent2D DefaultBlockSize(PixelFormat format) {
    return {DefaultBlockWidth(format), DefaultBlockHeight(format)};
}

[[nodiscard]] constexpr Extent3D NumLevelBlocks(const LevelInfo& info, u32 level) {
    return Extent3D{
        .width = AdjustSize(info.size.width, level, info.tile_size.width) << info.bpp_log2,
        .height = AdjustSize(info.size.height, level, info.tile_size.height),
        .depth = AdjustMipSize(info.size.depth, level),
    };
}

[[nodiscard]] constexpr Extent3D TileShift(const LevelInfo& info, u32 level) {
    if (level == 0 && info.num_levels == 1) {
        return Extent3D{
            .width = info.block.width,
            .height = info.block.height,
            .depth = info.block.depth,
        };
    }
    const Extent3D blocks = NumLevelBlocks(info, level);
    return Extent3D{
        .width = AdjustTileSize(info.block.width, GOB_SIZE_X, blocks.width),
        .height = AdjustTileSize(info.block.height, GOB_SIZE_Y, blocks.height),
        .depth = AdjustTileSize(info.block.depth, GOB_SIZE_Z, blocks.depth),
    };
}

[[nodiscard]] constexpr Extent2D GobSize(u32 bpp_log2, u32 block_height, u32 tile_width_spacing) {
    return Extent2D{
        .width = GOB_SIZE_X_SHIFT - bpp_log2 + tile_width_spacing,
        .height = GOB_SIZE_Y_SHIFT + block_height,
    };
}

[[nodiscard]] constexpr bool IsSmallerThanGobSize(Extent3D num_tiles, Extent2D gob,
                                                  u32 block_depth) {
    return num_tiles.width <= (1U << gob.width) || num_tiles.height <= (1U << gob.height) ||
           num_tiles.depth < (1U << block_depth);
}

[[nodiscard]] constexpr u32 StrideAlignment(Extent3D num_tiles, Extent3D block, Extent2D gob,
                                            u32 bpp_log2) {
    if (IsSmallerThanGobSize(num_tiles, gob, block.depth)) {
        return GOB_SIZE_X_SHIFT - bpp_log2;
    } else {
        return gob.width;
    }
}

[[nodiscard]] constexpr u32 StrideAlignment(Extent3D num_tiles, Extent3D block, u32 bpp_log2,
                                            u32 tile_width_spacing) {
    const Extent2D gob = GobSize(bpp_log2, block.height, tile_width_spacing);
    return StrideAlignment(num_tiles, block, gob, bpp_log2);
}

[[nodiscard]] constexpr Extent2D NumGobs(const LevelInfo& info, u32 level) {
    const Extent3D blocks = NumLevelBlocks(info, level);
    const Extent2D gobs{
        .width = Common::DivCeilLog2(blocks.width, GOB_SIZE_X_SHIFT),
        .height = Common::DivCeilLog2(blocks.height, GOB_SIZE_Y_SHIFT),
    };
    const Extent2D gob = GobSize(info.bpp_log2, info.block.height, info.tile_width_spacing);
    const bool is_small = IsSmallerThanGobSize(blocks, gob, info.block.depth);
    const u32 alignment = is_small ? 0 : info.tile_width_spacing;
    return Extent2D{
        .width = Common::AlignUpLog2(gobs.width, alignment),
        .height = gobs.height,
    };
}

[[nodiscard]] constexpr Extent3D LevelTiles(const LevelInfo& info, u32 level) {
    const Extent3D blocks = NumLevelBlocks(info, level);
    const Extent3D tile_shift = TileShift(info, level);
    const Extent2D gobs = NumGobs(info, level);
    return Extent3D{
        .width = Common::DivCeilLog2(gobs.width, tile_shift.width),
        .height = Common::DivCeilLog2(gobs.height, tile_shift.height),
        .depth = Common::DivCeilLog2(blocks.depth, tile_shift.depth),
    };
}

[[nodiscard]] constexpr u32 CalculateLevelSize(const LevelInfo& info, u32 level) {
    const Extent3D tile_shift = TileShift(info, level);
    const Extent3D tiles = LevelTiles(info, level);
    const u32 num_tiles = tiles.width * tiles.height * tiles.depth;
    const u32 shift = GOB_SIZE_SHIFT + tile_shift.width + tile_shift.height + tile_shift.depth;
    return num_tiles << shift;
}

[[nodiscard]] constexpr LevelArray CalculateLevelSizes(const LevelInfo& info, u32 num_levels) {
    ASSERT(num_levels <= MAX_MIP_LEVELS);
    LevelArray sizes{};
    for (u32 level = 0; level < num_levels; ++level) {
        sizes[level] = CalculateLevelSize(info, level);
    }
    return sizes;
}

[[nodiscard]] u32 CalculateLevelBytes(const LevelArray& sizes, u32 num_levels) {
    return std::reduce(sizes.begin(), sizes.begin() + num_levels, 0U);
}

[[nodiscard]] constexpr LevelInfo MakeLevelInfo(PixelFormat format, Extent3D size, Extent3D block,
                                                u32 tile_width_spacing, u32 num_levels) {
    const u32 bytes_per_block = BytesPerBlock(format);
    return {
        .size =
            {
                .width = size.width,
                .height = size.height,
                .depth = size.depth,
            },
        .block = block,
        .tile_size = DefaultBlockSize(format),
        .bpp_log2 = BytesPerBlockLog2(bytes_per_block),
        .tile_width_spacing = tile_width_spacing,
        .num_levels = num_levels,
    };
}

[[nodiscard]] constexpr LevelInfo MakeLevelInfo(const ImageInfo& info) {
    return MakeLevelInfo(info.format, info.size, info.block, info.tile_width_spacing,
                         info.resources.levels);
}

[[nodiscard]] constexpr u32 CalculateLevelOffset(PixelFormat format, Extent3D size, Extent3D block,
                                                 u32 tile_width_spacing, u32 level) {
    const LevelInfo info = MakeLevelInfo(format, size, block, tile_width_spacing, level);
    u32 offset = 0;
    for (u32 current_level = 0; current_level < level; ++current_level) {
        offset += CalculateLevelSize(info, current_level);
    }
    return offset;
}

[[nodiscard]] constexpr u32 AlignLayerSize(u32 size_bytes, Extent3D size, Extent3D block,
                                           u32 tile_size_y, u32 tile_width_spacing) {
    // https://github.com/Ryujinx/Ryujinx/blob/1c9aba6de1520aea5480c032e0ff5664ac1bb36f/Ryujinx.Graphics.Texture/SizeCalculator.cs#L134
    if (tile_width_spacing > 0) {
        const u32 alignment_log2 = GOB_SIZE_SHIFT + tile_width_spacing + block.height + block.depth;
        return Common::AlignUpLog2(size_bytes, alignment_log2);
    }
    const u32 aligned_height = Common::AlignUp(size.height, tile_size_y);
    while (block.height != 0 && aligned_height <= (1U << (block.height - 1)) * GOB_SIZE_Y) {
        --block.height;
    }
    while (block.depth != 0 && size.depth <= (1U << (block.depth - 1))) {
        --block.depth;
    }
    const u32 block_shift = GOB_SIZE_SHIFT + block.height + block.depth;
    const u32 num_blocks = size_bytes >> block_shift;
    if (size_bytes != num_blocks << block_shift) {
        return (num_blocks + 1) << block_shift;
    }
    return size_bytes;
}

[[nodiscard]] std::optional<SubresourceExtent> ResolveOverlapEqualAddress(const ImageInfo& new_info,
                                                                          const ImageBase& overlap,
                                                                          bool strict_size) {
    const ImageInfo& info = overlap.info;
    if (!IsBlockLinearSizeCompatible(new_info, info, 0, 0, strict_size)) {
        return std::nullopt;
    }
    if (new_info.block != info.block) {
        return std::nullopt;
    }
    const SubresourceExtent resources = new_info.resources;
    return SubresourceExtent{
        .levels = (std::max)(resources.levels, info.resources.levels),
        .layers = (std::max)(resources.layers, info.resources.layers),
    };
}

[[nodiscard]] std::optional<SubresourceExtent> ResolveOverlapRightAddress3D(
    const ImageInfo& new_info, GPUVAddr gpu_addr, const ImageBase& overlap, bool strict_size) {
    const auto slice_offsets = CalculateSliceOffsets(new_info);
    const u32 diff = static_cast<u32>(overlap.gpu_addr - gpu_addr);
    const auto it = std::ranges::find(slice_offsets, diff);
    if (it == slice_offsets.end()) {
        return std::nullopt;
    }
    const auto subresources = CalculateSliceSubresources(new_info);
    const SubresourceBase base = subresources[std::distance(slice_offsets.begin(), it)];
    const ImageInfo& info = overlap.info;
    if (!IsBlockLinearSizeCompatible(new_info, info, base.level, 0, strict_size)) {
        return std::nullopt;
    }
    const u32 mip_depth = AdjustMipSize(new_info.size.depth, base.level);
    if (mip_depth < info.size.depth + base.layer) {
        return std::nullopt;
    }
    if (MipBlockSize(new_info, base.level) != info.block) {
        return std::nullopt;
    }
    return SubresourceExtent{
        .levels = (std::max)(new_info.resources.levels, info.resources.levels + base.level),
        .layers = 1,
    };
}

[[nodiscard]] std::optional<SubresourceExtent> ResolveOverlapRightAddress2D(
    const ImageInfo& new_info, GPUVAddr gpu_addr, const ImageBase& overlap, bool strict_size) {
    const u64 layer_stride = new_info.layer_stride;
    const u64 new_size = layer_stride * new_info.resources.layers;
    const u64 diff = overlap.gpu_addr - gpu_addr;
    if (diff > new_size) {
        return std::nullopt;
    }
    const s32 base_layer = static_cast<s32>(diff / layer_stride);
    const s32 mip_offset = static_cast<s32>(diff % layer_stride);
    const std::array offsets = CalculateMipLevelOffsets(new_info);
    const auto end = offsets.begin() + new_info.resources.levels;
    const auto it = std::find(offsets.begin(), end, static_cast<u32>(mip_offset));
    if (it == end) {
        // Mipmap is not aligned to any valid size
        return std::nullopt;
    }
    const SubresourceBase base{
        .level = static_cast<s32>(std::distance(offsets.begin(), it)),
        .layer = base_layer,
    };
    const ImageInfo& info = overlap.info;
    if (!IsBlockLinearSizeCompatible(new_info, info, base.level, 0, strict_size)) {
        return std::nullopt;
    }
    if (MipBlockSize(new_info, base.level) != info.block) {
        return std::nullopt;
    }
    return SubresourceExtent{
        .levels = (std::max)(new_info.resources.levels, info.resources.levels + base.level),
        .layers = (std::max)(new_info.resources.layers, info.resources.layers + base.layer),
    };
}

[[nodiscard]] std::optional<OverlapResult> ResolveOverlapRightAddress(const ImageInfo& new_info,
                                                                      GPUVAddr gpu_addr,
                                                                      const ImageBase& overlap,
                                                                      bool strict_size) {
    std::optional<SubresourceExtent> resources;
    if (new_info.type != ImageType::e3D) {
        resources = ResolveOverlapRightAddress2D(new_info, gpu_addr, overlap, strict_size);
    } else {
        resources = ResolveOverlapRightAddress3D(new_info, gpu_addr, overlap, strict_size);
    }
    if (!resources) {
        return std::nullopt;
    }
    return OverlapResult{
        .gpu_addr = gpu_addr,
        .resources = *resources,
    };
}

[[nodiscard]] std::optional<OverlapResult> ResolveOverlapLeftAddress(const ImageInfo& new_info,
                                                                     GPUVAddr gpu_addr,
                                                                     const ImageBase& overlap,
                                                                     bool strict_size) {
    const std::optional<SubresourceBase> base = overlap.TryFindBase(gpu_addr);
    if (!base) {
        return std::nullopt;
    }
    const ImageInfo& info = overlap.info;
    if (!IsBlockLinearSizeCompatible(new_info, info, base->level, 0, strict_size)) {
        return std::nullopt;
    }
    if (new_info.block != MipBlockSize(info, base->level)) {
        return std::nullopt;
    }
    const SubresourceExtent resources = new_info.resources;
    s32 layers;
    if (info.type == ImageType::e3D) {
        const u32 mip_depth = AdjustMipSize(info.size.depth, base->level);
        if (mip_depth < new_info.size.depth + base->layer) {
            return std::nullopt;
        }
        layers = 1;
    } else {
        layers = (std::max)(info.resources.layers, resources.layers + base->layer);
    }
    return OverlapResult{
        .gpu_addr = overlap.gpu_addr,
        .resources =
            {
                .levels = (std::max)(resources.levels + base->level, info.resources.levels),
                .layers = layers,
            },
    };
}

[[nodiscard]] Extent2D PitchLinearAlignedSize(const ImageInfo& info) {
    // https://github.com/Ryujinx/Ryujinx/blob/1c9aba6de1520aea5480c032e0ff5664ac1bb36f/Ryujinx.Graphics.Texture/SizeCalculator.cs#L212
    static constexpr u32 STRIDE_ALIGNMENT = 32;
    ASSERT(info.type == ImageType::Linear);
    const Extent2D num_tiles{
        .width = Common::DivCeil(info.size.width, DefaultBlockWidth(info.format)),
        .height = Common::DivCeil(info.size.height, DefaultBlockHeight(info.format)),
    };
    const u32 width_alignment = STRIDE_ALIGNMENT / BytesPerBlock(info.format);
    return Extent2D{
        .width = Common::AlignUp(num_tiles.width, width_alignment),
        .height = num_tiles.height,
    };
}

[[nodiscard]] Extent3D BlockLinearAlignedSize(const ImageInfo& info, u32 level) {
    // https://github.com/Ryujinx/Ryujinx/blob/1c9aba6de1520aea5480c032e0ff5664ac1bb36f/Ryujinx.Graphics.Texture/SizeCalculator.cs#L176
    ASSERT(info.type != ImageType::Linear);
    const Extent3D size = AdjustMipSize(info.size, level);
    const Extent3D num_tiles{
        .width = Common::DivCeil(size.width, DefaultBlockWidth(info.format)),
        .height = Common::DivCeil(size.height, DefaultBlockHeight(info.format)),
        .depth = size.depth,
    };
    const u32 bpp_log2 = BytesPerBlockLog2(info.format);
    const u32 alignment = StrideAlignment(num_tiles, info.block, bpp_log2, info.tile_width_spacing);
    const Extent3D mip_block = AdjustMipBlockSize(num_tiles, info.block, 0, info.resources.levels);
    return Extent3D{
        .width = Common::AlignUpLog2(num_tiles.width, alignment),
        .height = Common::AlignUpLog2(num_tiles.height, GOB_SIZE_Y_SHIFT + mip_block.height),
        .depth = Common::AlignUpLog2(num_tiles.depth, GOB_SIZE_Z_SHIFT + mip_block.depth),
    };
}

[[nodiscard]] constexpr u32 NumBlocksPerLayer(const ImageInfo& info, Extent2D tile_size,
                                             s32 first_level = 0) noexcept {
    u32 num_blocks = 0;
    for (s32 level = first_level; level < info.resources.levels; ++level) {
        const Extent3D mip_size = AdjustMipSize(info.size, level);
        num_blocks += NumBlocks(mip_size, tile_size);
    }
    return num_blocks;
}

[[nodiscard]] u32 NumSlices(const ImageInfo& info) noexcept {
    ASSERT(info.type == ImageType::e3D);
    u32 num_slices = 0;
    for (s32 level = 0; level < info.resources.levels; ++level) {
        num_slices += AdjustMipSize(info.size.depth, level);
    }
    return num_slices;
}

/// The rows of a pitch-linear copy, each handed to `write(guest offset, bytes, size)`: the one
/// layout code of the write-back into guest memory and of the private span leg (plan Stage 2C).
template <typename Write>
void SwizzlePitchLinearRows(const ImageInfo& info, const BufferImageCopy& copy,
                            std::span<const u8> memory, Write&& write) {
    ASSERT(copy.image_offset.z == 0);
    ASSERT(copy.image_extent.depth == 1);
    ASSERT(copy.image_subresource.base_level == 0);
    ASSERT(copy.image_subresource.base_layer == 0);
    ASSERT(copy.image_subresource.num_layers == 1);

    const u32 bytes_per_block = BytesPerBlock(info.format);
    const u32 row_length = copy.image_extent.width * bytes_per_block;
    const u32 guest_offset_x = copy.image_offset.x * bytes_per_block;

    for (u32 line = 0; line < copy.image_extent.height; ++line) {
        const u32 host_offset_y = line * info.pitch;
        const u32 guest_offset_y = (copy.image_offset.y + line) * info.pitch;
        const u32 guest_offset = guest_offset_x + guest_offset_y;
        write(guest_offset, memory.data() + host_offset_y, row_length);
    }
}

// Compute on exactly the mapped row/layer bytes. Compare the direct output against the
// independent span destination, never the padding between texels, layers or levels.
struct SpanCheck {
    std::span<const BookLanding::Ticket> tickets;
    const ImagePages* pages;
    std::vector<u8> reference;
    std::vector<u8> footprint;
    bool keep_x8 = false; ///< The upper 8 bits of each texel are memory's

    template <typename Fn>
    void Written(size_t offset, size_t size, Fn&& fn) const {
        if (!On()) {
            return;
        }
        if (footprint.empty()) {
            fn(offset, size); // a pitch row is already exact
            return;
        }
        const auto end = footprint.begin() + offset + size;
        for (auto it = footprint.begin() + offset; it != end;) {
            it = std::find(it, end, u8{1});
            if (it == end) {
                break;
            }
            const auto stop = std::find(it, end, u8{0});
            fn(static_cast<size_t>(it - footprint.begin()), static_cast<size_t>(stop - it));
            it = stop;
        }
    }

    [[nodiscard]] bool On() const {
        return pages ? !tickets.empty() : !tickets.empty() && tickets.front();
    }

    std::vector<std::pair<u64, u64>>* refused = nullptr; ///< Out, if given: ranges of texels guest memory has not got
    mutable bool complete = true;
    /// Lands the texels of `offset` at `device`; whether guest memory has them now.
    bool Land(const BookLanding::Ticket& ticket, DAddr device, size_t offset, size_t bytes) const {
#ifdef NX2_COH_DIAG
        if (ticket && (offset > reference.size() || bytes > reference.size() - offset))
            CohBook::Feed::SaveUnlanded(&*ticket, CohBook::Feed::Unlanded::Short);
#endif
        const bool landed = BookLanding::LandGuest(ticket, device, device + bytes, reference.data() + offset, keep_x8) == bytes;
        if (refused != nullptr && !landed) {
            refused->emplace_back(offset, offset + bytes);
        }
        return landed;
    }
    mutable std::vector<DAddr> spans; ///< Where each span of `pages` begins: the ticket of the same place is its own
    void Plan(Tegra::MemoryManager& memory, GPUVAddr gpu, size_t offset, size_t size) const {
        if (!On()) {
            return;
        }
        if (pages) {
            if (spans.empty()) {
                pages->ForAllSpans([&](const ImagePages::Span& span) { spans.push_back(span.device); });
            }
            size_t found = 0;
            pages->ForRuns(offset, offset + size, [&](u64 at, DAddr device, u64 bytes) {
                const auto span = std::ranges::upper_bound(spans, device) - spans.begin() - 1;
#ifdef NX2_COH_DIAG
                if (pages->planted) { // (in one device range: the mapping says the same)
                    const bool same = memory.GpuToCpuAddress(gpu + (at - offset)) == device;
                    GateDiag::Add(GateDiag::Key::PagesCompared);
                    GateDiag::Add(GateDiag::Key::PagesDiffer, same ? 0 : 1);
                }
#endif
                complete &= Land(tickets[span], device, at, bytes);
                found += bytes;
            });
            complete &= found == size; // (a hole)
#ifdef NX2_COH_DIAG
            if (found != size) for (const auto& ticket : tickets) if (ticket) CohBook::Feed::SaveUnlanded(&*ticket, CohBook::Feed::Unlanded::NoMapping);
#endif
            if (refused != nullptr && found != size) {
                refused->emplace_back(offset, offset + size);
            }
            return;
        }
        if (!size) return;
        const auto& ticket = tickets.front();
        auto part = ticket.At(offset, size);
#ifdef NX2_COH_DIAG
        if (CohBook::Feed::PlantUnmapped(&*ticket)) part.size = 0;
#endif
        if (part.size) complete &= Land(ticket, part.device, offset, part.size);
        if (part.size != size) {
            complete = false;
#ifdef NX2_COH_DIAG
            CohBook::Feed::SaveUnlanded(&*ticket, CohBook::Feed::Unlanded::NoMapping);
#endif
            if (refused != nullptr) {
                refused->emplace_back(offset + part.size, offset + size);
            }
        }
    }
};

void SwizzlePitchLinearImage(Tegra::MemoryManager& gpu_memory, GPUVAddr gpu_addr,
                             const ImageInfo& info, const BufferImageCopy& copy,
                             std::span<const u8> memory, const SpanCheck& check) {
    SwizzlePitchLinearRows(info, copy, memory, [&](u32 guest_offset, const u8*, u32 size) {
        check.Plan(gpu_memory, gpu_addr + guest_offset, guest_offset, size);
    });
}

/// The layers of one level of a block-linear copy, each swizzled by `with_dst(guest offset,
/// subresource size, fill)`, which calls `fill(span)` on the guest bytes of that layer: the one
/// layout code of the write-back into guest memory and of the private span leg.
template <typename WithDst>
void SwizzleBlockLinearLayers(const ImageInfo& info, const BufferImageCopy& copy,
                              std::span<const u8> input, bool native_tiling, WithDst&& with_dst) {
    const Extent3D size = info.size;
    const LevelInfo level_info = MakeLevelInfo(info);
    const Extent2D tile_size = DefaultBlockSize(info.format);
    const u32 bytes_per_block = BytesPerBlock(info.format);

    const s32 level = copy.image_subresource.base_level;
    const Extent3D level_size = AdjustMipSize(size, level);
    const u32 num_blocks_per_layer = NumBlocks(level_size, tile_size);
    const u32 host_bytes_per_layer = num_blocks_per_layer * bytes_per_block;

    UNIMPLEMENTED_IF(copy.image_offset.x != 0);
    UNIMPLEMENTED_IF(copy.image_offset.y != 0);
    UNIMPLEMENTED_IF(copy.image_offset.z != 0);
    UNIMPLEMENTED_IF(copy.image_extent != level_size);

    const Extent3D num_tiles = AdjustTileSize(level_size, tile_size);
    const Extent3D block =
        AdjustMipBlockSize(num_tiles, level_info.block, level, level_info.num_levels);

    size_t host_offset = copy.buffer_offset;

    const u32 num_levels = info.resources.levels;
    const std::array sizes = CalculateLevelSizes(level_info, num_levels);
    size_t guest_offset = CalculateLevelBytes(sizes, level);
    const size_t layer_stride =
        info.layer_stride != 0 ? info.layer_stride : CalculateLayerStride(info);
    const size_t subresource_size = sizes[level];

    for (s32 layer = 0; layer < info.resources.layers; ++layer) {
        const std::span<const u8> src = input.subspan(host_offset);
        with_dst(guest_offset, subresource_size, [&](std::span<u8> dst) {
            SwizzleTexture(dst, src, bytes_per_block, num_tiles.width, num_tiles.height,
                           num_tiles.depth, block.height, block.depth,
                           StrideAlignment(num_tiles, info.block, BytesPerBlockLog2(info.format),
                                           info.tile_width_spacing),
                           native_tiling);
        });

        host_offset += host_bytes_per_layer;
        guest_offset += layer_stride;
    }
    ASSERT(host_offset - copy.buffer_offset == copy.buffer_size);
}

void SwizzleBlockLinearImage(Tegra::MemoryManager& gpu_memory, GPUVAddr gpu_addr,
                             const ImageInfo& info, const BufferImageCopy& copy,
                             std::span<const u8> input, Common::ScratchBuffer<u8>& tmp_buffer,
                             const SpanCheck& check) {
    SwizzleBlockLinearLayers(
        info, copy, input, gpu_memory.UsesNativeTiling() && !info.maxwell_order,
        [&](size_t guest_offset, size_t subresource_size, auto&&) {
            check.Written(guest_offset, subresource_size, [&](size_t offset, size_t bytes) {
                check.Plan(gpu_memory, gpu_addr + offset, offset, bytes);
            });
        });
}

} // Anonymous namespace

u64 CalculateGuestSizeInBytes(const ImageInfo& info) noexcept {
    if (info.type == ImageType::Buffer) {
        return u64{info.size.width} * BytesPerBlock(info.format);
    }
    if (info.type == ImageType::Linear) {
        return u64{info.pitch} * Common::DivCeil(info.size.height, DefaultBlockHeight(info.format));
    }
    if (info.resources.layers > 1) {
        ASSERT(info.layer_stride != 0);
        return u64{info.layer_stride} * static_cast<u32>(info.resources.layers);
    } else {
        return CalculateLayerSize(info);
    }
}

u64 CalculateUnswizzledSizeBytes(const ImageInfo& info, s32 first_level) noexcept {
    if (info.type == ImageType::Buffer) {
        return u64{info.size.width} * BytesPerBlock(info.format);
    }
    if (info.type == ImageType::Linear) {
        return u64{info.pitch} * Common::DivCeil(info.size.height, DefaultBlockHeight(info.format));
    }
    const Extent2D tile_size = DefaultBlockSize(info.format);
    return u64{NumBlocksPerLayer(info, tile_size, first_level)} *
           static_cast<u32>(info.resources.layers) * BytesPerBlock(info.format);
}

bool AstcDataLooksOpaque(std::span<const u8> data) noexcept {
    return Tegra::Texture::ASTC::IsOpaque(data);
}

u64 CalculateConvertedSizeBytes(const ImageInfo& info) noexcept {
    if (info.type == ImageType::Buffer) {
        return u64{info.size.width} * BytesPerBlock(info.format);
    }
    static constexpr Extent2D TILE_SIZE{1, 1};
    if (IsPixelFormatASTC(info.format) &&
        Settings::GetAstcRecompression() != Settings::AstcRecompression::Uncompressed) {
        const u32 bpp_div =
            Settings::GetAstcRecompression() == Settings::AstcRecompression::Bc1 ||
                    info.astc_opaque
                ? 2
                : 1;
        // NumBlocksPerLayer doesn't account for this correctly, so we have to do it manually.
        u64 output_size = 0;
        for (s32 i = 0; i < info.resources.levels; i++) {
            const auto mip_size = AdjustMipSize(info.size, i);
            const u64 plane_dim =
                u64{Common::AlignUp(mip_size.width, 4U)} * Common::AlignUp(mip_size.height, 4U);
            output_size +=
                (plane_dim * info.size.depth * static_cast<u32>(info.resources.layers)) / bpp_div;
        }
        return output_size;
    }
    return u64{NumBlocksPerLayer(info, TILE_SIZE)} * static_cast<u32>(info.resources.layers) *
           ConvertedBytesPerBlock(info.format);
}

u32 CalculateLayerStride(const ImageInfo& info) noexcept {
    ASSERT(info.type != ImageType::Linear);
    const u32 layer_size = CalculateLayerSize(info);
    const Extent3D size = info.size;
    const Extent3D block = info.block;
    const u32 tile_size_y = DefaultBlockHeight(info.format);
    return AlignLayerSize(layer_size, size, block, tile_size_y, info.tile_width_spacing);
}

u32 CalculateLayerSize(const ImageInfo& info) noexcept {
    ASSERT(info.type != ImageType::Linear);
    return CalculateLevelOffset(info.format, info.size, info.block, info.tile_width_spacing,
                                info.resources.levels);
}

LevelArray CalculateMipLevelOffsets(const ImageInfo& info) noexcept {
    if (info.type == ImageType::Linear) {
        return {};
    }
    if (info.resources.levels > static_cast<s32>(MAX_MIP_LEVELS)) {
        LOG_ERROR(HW_GPU, "Image has too many mip levels={}, maximum supported is={}", info.resources.levels, MAX_MIP_LEVELS);
        return {};
    }
    const LevelInfo level_info = MakeLevelInfo(info);
    LevelArray offsets{};
    u32 offset = 0;
    for (s32 level = 0; level < info.resources.levels; ++level) {
        offsets[level] = offset;
        offset += CalculateLevelSize(level_info, level);
    }
    return offsets;
}

LevelArray CalculateMipLevelSizes(const ImageInfo& info) noexcept {
    const u32 num_levels = info.resources.levels;
    const LevelInfo level_info = MakeLevelInfo(info);
    LevelArray sizes{};
    for (u32 level = 0; level < num_levels; ++level) {
        sizes[level] = CalculateLevelSize(level_info, level);
    }
    return sizes;
}

boost::container::small_vector<u32, 16> CalculateSliceOffsets(const ImageInfo& info) {
    ASSERT(info.type == ImageType::e3D);
    boost::container::small_vector<u32, 16> offsets;
    offsets.reserve(NumSlices(info));

    const LevelInfo level_info = MakeLevelInfo(info);
    u32 mip_offset = 0;
    for (s32 level = 0; level < info.resources.levels; ++level) {
        const Extent3D tile_shift = TileShift(level_info, level);
        const Extent3D tiles = LevelTiles(level_info, level);
        const u32 gob_size_shift = tile_shift.height + GOB_SIZE_SHIFT;
        const u32 slice_size = (tiles.width * tiles.height) << gob_size_shift;
        const u32 z_mask = (1U << tile_shift.depth) - 1;
        const u32 depth = AdjustMipSize(info.size.depth, level);
        for (u32 slice = 0; slice < depth; ++slice) {
            const u32 z_low = slice & z_mask;
            const u32 z_high = slice & ~z_mask;
            offsets.push_back(mip_offset + (z_low << gob_size_shift) + (z_high * slice_size));
        }
        mip_offset += CalculateLevelSize(level_info, level);
    }
    return offsets;
}

boost::container::small_vector<SubresourceBase, 16> CalculateSliceSubresources(
    const ImageInfo& info) {
    ASSERT(info.type == ImageType::e3D);
    boost::container::small_vector<SubresourceBase, 16> subresources;
    subresources.reserve(NumSlices(info));
    for (s32 level = 0; level < info.resources.levels; ++level) {
        const s32 depth = AdjustMipSize(info.size.depth, level);
        for (s32 slice = 0; slice < depth; ++slice) {
            subresources.emplace_back(SubresourceBase{
                .level = level,
                .layer = slice,
            });
        }
    }
    return subresources;
}

u32 CalculateLevelStrideAlignment(const ImageInfo& info, u32 level) {
    const Extent2D tile_size = DefaultBlockSize(info.format);
    const Extent3D level_size = AdjustMipSize(info.size, level);
    const Extent3D num_tiles = AdjustTileSize(level_size, tile_size);
    const Extent3D block = AdjustMipBlockSize(num_tiles, info.block, level, info.resources.levels);
    const u32 bpp_log2 = BytesPerBlockLog2(info.format);
    return StrideAlignment(num_tiles, block, bpp_log2, info.tile_width_spacing);
}

u32 CalculateSwizzleStrideAlignment(const ImageInfo& info, s32 level) {
    const Extent3D num_tiles =
        AdjustTileSize(AdjustMipSize(info.size, level), DefaultBlockSize(info.format));
    return StrideAlignment(num_tiles, info.block, BytesPerBlockLog2(info.format),
                           info.tile_width_spacing);
}

PixelFormat PixelFormatFromTIC(const TICEntry& config) noexcept {
    return PixelFormatFromTextureInfo(config.format, config.r_type, config.g_type, config.b_type,
                                      config.a_type, config.srgb_conversion);
}

ImageViewType RenderTargetImageViewType(const ImageInfo& info) noexcept {
    switch (info.type) {
    case ImageType::e2D:
        return info.resources.layers > 1 ? ImageViewType::e2DArray : ImageViewType::e2D;
    case ImageType::e3D:
        return ImageViewType::e2DArray;
    case ImageType::Linear:
        return ImageViewType::e2D;
    default:
        UNIMPLEMENTED_MSG("Unimplemented image type={}", static_cast<int>(info.type));
        return ImageViewType{};
    }
}

boost::container::small_vector<ImageCopy, 16> MakeShrinkImageCopies(const ImageInfo& dst,
                                                                    const ImageInfo& src,
                                                                    SubresourceBase base,
                                                                    u32 up_scale, u32 down_shift) {
    ASSERT(dst.resources.levels >= src.resources.levels);

    const bool is_dst_3d = dst.type == ImageType::e3D;
    if (is_dst_3d) {
        ASSERT(src.type == ImageType::e3D);
        ASSERT(src.resources.levels == 1);
    }
    const bool both_2d{src.type == ImageType::e2D && dst.type == ImageType::e2D};
    boost::container::small_vector<ImageCopy, 16> copies;
    copies.reserve(src.resources.levels);
    for (s32 level = 0; level < src.resources.levels; ++level) {
        ImageCopy& copy = copies.emplace_back();
        copy.src_subresource = SubresourceLayers{
            .base_level = level,
            .base_layer = 0,
            .num_layers = src.resources.layers,
        };
        copy.dst_subresource = SubresourceLayers{
            .base_level = base.level + level,
            .base_layer = is_dst_3d ? 0 : base.layer,
            .num_layers = is_dst_3d ? 1 : src.resources.layers,
        };
        copy.src_offset = Offset3D{
            .x = 0,
            .y = 0,
            .z = 0,
        };
        copy.dst_offset = Offset3D{
            .x = 0,
            .y = 0,
            .z = is_dst_3d ? base.layer : 0,
        };
        const Extent3D mip_size = AdjustMipSize(dst.size, base.level + level);
        copy.extent = AdjustSamplesSize(mip_size, dst.num_samples);
        if (is_dst_3d) {
            copy.extent.depth = src.size.depth;
        }
        copy.extent.width = std::max<u32>((copy.extent.width * up_scale) >> down_shift, 1);
        if (both_2d) {
            copy.extent.height = std::max<u32>((copy.extent.height * up_scale) >> down_shift, 1);
        }
    }
    return copies;
}

boost::container::small_vector<ImageCopy, 16> MakeReinterpretImageCopies(const ImageInfo& src,
                                                                         u32 up_scale,
                                                                         u32 down_shift) {
    boost::container::small_vector<ImageCopy, 16> copies;
    copies.reserve(src.resources.levels);
    const bool is_3d = src.type == ImageType::e3D;
    for (s32 level = 0; level < src.resources.levels; ++level) {
        ImageCopy& copy = copies.emplace_back();
        copy.src_subresource = SubresourceLayers{
            .base_level = level,
            .base_layer = 0,
            .num_layers = src.resources.layers,
        };
        copy.dst_subresource = SubresourceLayers{
            .base_level = level,
            .base_layer = 0,
            .num_layers = src.resources.layers,
        };
        copy.src_offset = Offset3D{
            .x = 0,
            .y = 0,
            .z = 0,
        };
        copy.dst_offset = Offset3D{
            .x = 0,
            .y = 0,
            .z = 0,
        };
        const Extent3D mip_size = AdjustMipSize(src.size, level);
        copy.extent = AdjustSamplesSize(mip_size, src.num_samples);
        if (is_3d) {
            copy.extent.depth = src.size.depth;
        }
        copy.extent.width = std::max<u32>((copy.extent.width * up_scale) >> down_shift, 1);
        copy.extent.height = std::max<u32>((copy.extent.height * up_scale) >> down_shift, 1);
    }
    return copies;
}

bool IsValidEntry(const Tegra::MemoryManager& gpu_memory, const TICEntry& config) {
    const GPUVAddr address = config.Address();
    if (address == 0) {
        return false;
    }
    if (address >= (1ULL << 40)) {
        return false;
    }
    if (gpu_memory.GpuToCpuAddress(address).has_value()) {
        return true;
    }
    const ImageInfo info{TextureViewHeader(config, gpu_memory.UsesNativeTiling())};
    const size_t guest_size_bytes = CalculateGuestSizeInBytes(info);
    return gpu_memory.GpuToCpuAddress(address, guest_size_bytes).has_value();
}

// Sum of |a[i] - b[i]|. A row of the scored window has at most 2048 bytes: u32 cannot overflow.
static u32 SumOfDifferences(const u8* a, const u8* b, size_t size) {
    u32 sum = 0;
    for (size_t i = 0; i < size; ++i) {
        sum += static_cast<u32>(std::abs(int{a[i]} - int{b[i]}));
    }
    return sum;
}

std::optional<std::array<double, 2>> HintedOrderEdges(const ImageInfo& info,
                                                      std::span<const u8> guest) {
    // smo-r3/judge.py `score`, on a centred window of whole level-0 GOBs of layer and slice 0
    // (slice 1 too for 3D: the z edge). Native order differs from Maxwell order only by the
    // exchange of GOB offset bits 5 and 6. Rows narrower than a GOB or shorter than one would
    // pull padding into the other order: no verdict.
    using VideoCore::Surface::PixelFormat;
    if (info.type == ImageType::Linear || info.type == ImageType::Buffer || info.num_samples != 1) {
        return std::nullopt;
    }
    enum class Decode { Bytes, Half, BCn, Astc } decode;
    switch (info.format) {
    case PixelFormat::R8_UNORM:
    case PixelFormat::R8G8_UNORM:
    case PixelFormat::A8B8G8R8_UNORM:
    case PixelFormat::A8B8G8R8_SRGB:
    case PixelFormat::B8G8R8A8_UNORM:
    case PixelFormat::B8G8R8A8_SRGB:
        decode = Decode::Bytes;
        break;
    case PixelFormat::R16_FLOAT:
    case PixelFormat::R16G16B16A16_FLOAT:
        decode = Decode::Half;
        break;
    case PixelFormat::BC1_RGBA_UNORM:
    case PixelFormat::BC1_RGBA_SRGB:
    case PixelFormat::BC3_UNORM:
    case PixelFormat::BC3_SRGB:
    case PixelFormat::BC4_UNORM:
    case PixelFormat::BC5_UNORM:
    case PixelFormat::BC5_SNORM:
    case PixelFormat::BC6H_UFLOAT:
    case PixelFormat::BC7_UNORM:
    case PixelFormat::BC7_SRGB:
        decode = Decode::BCn;
        break;
    case PixelFormat::ASTC_2D_4X4_UNORM:
    case PixelFormat::ASTC_2D_4X4_SRGB:
    case PixelFormat::ASTC_2D_8X6_UNORM:
    case PixelFormat::ASTC_2D_8X6_SRGB:
    case PixelFormat::ASTC_2D_8X8_UNORM:
    case PixelFormat::ASTC_2D_8X8_SRGB:
        decode = Decode::Astc;
        break;
    default:
        return std::nullopt;
    }
    const u32 bpp_log2 = BytesPerBlockLog2(info.format);
    const Extent2D tile = DefaultBlockSize(info.format);
    const LevelInfo level_info = MakeLevelInfo(info);
    const Extent3D num_tiles = AdjustTileSize(info.size, tile);
    const Extent3D block = AdjustMipBlockSize(num_tiles, level_info.block, 0, level_info.num_levels);
    const Extent2D gob = GobSize(bpp_log2, info.block.height, info.tile_width_spacing);
    const u32 stride = Common::AlignUpLog2(num_tiles.width, StrideAlignment(num_tiles, info.block,
                                                                           gob, bpp_log2))
                       << bpp_log2;
    const u32 full_x = (num_tiles.width << bpp_log2) / GOB_SIZE_X;
    const u32 full_y = num_tiles.height / GOB_SIZE_Y;
    if (full_x == 0 || full_y == 0) {
        return std::nullopt;
    }
    const u32 cols = (std::min)(full_x, 16U);
    const u32 rows = (std::min)(full_y, (std::max)(1U, 128U / cols));
    const u32 gx0 = (full_x - cols) / 2;
    const u32 gy0 = (full_y - rows) / 2;
    const u32 gobs_in_x = Common::DivCeilLog2(stride, GOB_SIZE_X_SHIFT);
    const u64 block_size = u64{gobs_in_x} << (GOB_SIZE_SHIFT + block.height + block.depth);
    const u32 slices = info.type == ImageType::e3D && num_tiles.depth > 1 ? 2 : 1;
    const u32 width_bytes = cols * GOB_SIZE_X;
    const u32 height_lines = rows * GOB_SIZE_Y;
    // Linear block bytes of the window, per order and slice.
    std::array<std::vector<u8>, 4> lines;
    for (u32 order = 0; order < 2; ++order) {
        for (u32 z = 0; z < slices; ++z) {
            auto& out = lines[order * 2 + z];
            out.resize(size_t{width_bytes} * height_lines);
            const u64 slice_size =
                u64{Common::DivCeilLog2(num_tiles.height, block.height + GOB_SIZE_Y_SHIFT)} * block_size;
            const u64 offset_z = (z >> block.depth) * slice_size +
                                 ((u64{z} & ((1U << block.depth) - 1)) << (GOB_SIZE_SHIFT + block.height));
            for (u32 gy = 0; gy < rows; ++gy) {
                const u32 y_gob = gy0 + gy;
                const u64 offset_y = (y_gob >> block.height) * block_size +
                                     (u64{y_gob & ((1U << block.height) - 1)} << GOB_SIZE_SHIFT);
                for (u32 gx = 0; gx < cols; ++gx) {
                    const u64 base = offset_z + offset_y +
                                     (u64{gx0 + gx} << (GOB_SIZE_SHIFT + block.height + block.depth));
                    if (base + GOB_SIZE > guest.size()) {
                        return std::nullopt;
                    }
                    for (u32 y = 0; y < GOB_SIZE_Y; ++y) {
                        for (u32 x = 0; x < GOB_SIZE_X; ++x) {
                            u32 at = (x & 15) | ((x & 16) << 1) | ((x & 32) << 3) | ((y & 1) << 4) |
                                     ((y & 6) << 5);
                            if (order == 0) {
                                at ^= (((at >> 5) ^ (at >> 6)) & 1) * 96;
                            }
                            out[size_t{gy * GOB_SIZE_Y + y} * width_bytes + gx * GOB_SIZE_X + x] =
                                guest[base + at];
                        }
                    }
                }
            }
        }
    }
    // Texels: bytes as channels, or the shipping BCn/ASTC decoders.
    const u32 width = (width_bytes >> bpp_log2) * tile.width;
    const u32 height = height_lines * tile.height;
    u32 channels = 1U << bpp_log2;
    if (decode == Decode::Half) {
        channels /= 2;
    } else if (decode == Decode::BCn) {
        channels = ConvertedBytesPerBlock(info.format);
    } else if (decode == Decode::Astc) {
        channels = 4;
    }
    // A half as its rank in 8 bits: sign, exponent and two bits of the fraction.
    const auto rank_halves = [](std::span<const u8> halves) {
        std::vector<u8> ranks(halves.size() / 2);
        for (size_t i = 0; i < ranks.size(); ++i) {
            const u32 high = halves[i * 2 + 1];
            ranks[i] = static_cast<u8>((high & 0x80) != 0 ? 128 - (high & 0x7f) : 128 + high);
        }
        return ranks;
    };
    std::array<std::vector<u8>, 4> texels;
    for (u32 i = 0; i < 4; ++i) {
        if (lines[i].empty()) continue;
        if (decode == Decode::Bytes) {
            texels[i] = std::move(lines[i]);
            continue;
        }
        if (decode == Decode::Half) {
            texels[i] = rank_halves(lines[i]);
            continue;
        }
        texels[i].assign(size_t{width} * height * channels, 0);
        if (decode == Decode::Astc) {
            Tegra::Texture::ASTC::Decompress(lines[i], width, height, 1, tile.width, tile.height,
                                              texels[i]);
        } else {
            BufferImageCopy copy{
                .buffer_offset = 0,
                .buffer_size = lines[i].size(),
                .buffer_row_length = width,
                .buffer_image_height = height,
                .image_subresource = {.base_level = 0, .base_layer = 0, .num_layers = 1},
                .image_offset = {0, 0, 0},
                .image_extent = {width, height, 1},
            };
            DecompressBCn(lines[i], texels[i], copy, info.format);
            if (info.format == PixelFormat::BC6H_UFLOAT) {
                texels[i] = rank_halves(texels[i]);
            } else if (info.format == PixelFormat::BC5_SNORM) {
                for (u8& value : texels[i]) {
                    value ^= 0x80; // -128..127 as 0..255
                }
            }
        }
    }
    if (info.format == PixelFormat::BC6H_UFLOAT) {
        channels /= 2;
    }
    std::array<double, 2> edges{};
    const size_t pitch = size_t{width} * channels;
    for (u32 order = 0; order < 2; ++order) {
        const auto& a = texels[order * 2];
        u64 dx = 0, dy = 0, dz = 0;
        for (u32 y = 0; y < height; ++y) {
            // One pass per direction, without edge tests inside, so that each vectorises.
            const u8* const row = a.data() + y * pitch;
            dx += SumOfDifferences(row, row + channels, pitch - channels);
            if (y + 1 < height) dy += SumOfDifferences(row, row + pitch, pitch);
            if (slices == 2) {
                dz += SumOfDifferences(row, texels[order * 2 + 1].data() + y * pitch, pitch);
            }
        }
        double e = 0;
        if (width > 1) e += double(dx) / (double(width - 1) * height * channels);
        if (height > 1) e += double(dy) / (double(height - 1) * pitch);
        if (slices == 2) e += double(dz) / (double(height) * pitch);
        edges[order] = e;
    }
    return edges;
}

boost::container::small_vector<BufferImageCopy, 16> UnswizzleImage(Tegra::MemoryManager& gpu_memory,
                                                                   GPUVAddr gpu_addr,
                                                                   const ImageInfo& info,
                                                                   std::span<const u8> input,
                                                                   std::span<u8> output,
                                                                   s32 first_level) {
    const Nx2Perf::ScopedNs cc_ns{Nx2Perf::Counter::CcTexLayoutNs, Nx2Perf::enabled}; // copycensus
    const size_t guest_size_bytes = input.size_bytes();
    Nx2Perf::Add(info.type == ImageType::Linear ? Nx2Perf::Counter::CcTexLinearBytes
                                                : Nx2Perf::Counter::CcTexDeswizzleBytes,
                 guest_size_bytes);
    const u32 bpp_log2 = BytesPerBlockLog2(info.format);
    const Extent2D tile_size = DefaultBlockSize(info.format);
    const Extent3D size = info.size;

    if (info.type == ImageType::Linear) {
        ASSERT(output.size_bytes() >= guest_size_bytes);
        gpu_memory.ReadBlockUnsafe(gpu_addr, output.data(), guest_size_bytes);

        ASSERT((info.pitch >> bpp_log2) << bpp_log2 == info.pitch);
        return {{
            .buffer_offset = 0,
            .buffer_size = guest_size_bytes,
            .buffer_row_length = info.pitch * tile_size.width >> bpp_log2,
            .buffer_image_height = size.height,
            .image_subresource =
                {
                    .base_level = 0,
                    .base_layer = 0,
                    .num_layers = 1,
                },
            .image_offset = {0, 0, 0},
            .image_extent = size,
        }};
    }
    const LevelInfo level_info = MakeLevelInfo(info);
    const s32 num_layers = info.resources.layers;
    const s32 num_levels = info.resources.levels;
    const std::array level_sizes = CalculateLevelSizes(level_info, num_levels);
    const Extent2D gob = GobSize(bpp_log2, info.block.height, info.tile_width_spacing);
    const u32 layer_stride =
        info.layer_stride != 0 ? info.layer_stride : CalculateLayerStride(info);
    size_t guest_offset = 0;
    size_t host_offset = 0;
    boost::container::small_vector<BufferImageCopy, 16> copies(num_levels - first_level);

    for (s32 level = first_level; level < num_levels; ++level) {
        const Extent3D level_size = AdjustMipSize(size, level);
        const u32 num_blocks_per_layer = NumBlocks(level_size, tile_size);
        const u32 host_bytes_per_layer = num_blocks_per_layer << bpp_log2;
        copies[level - first_level] = BufferImageCopy{
            .buffer_offset = host_offset,
            .buffer_size = static_cast<size_t>(host_bytes_per_layer) * num_layers,
            .buffer_row_length = Common::AlignUp(level_size.width, tile_size.width),
            .buffer_image_height = Common::AlignUp(level_size.height, tile_size.height),
            .image_subresource =
                {
                    .base_level = level - first_level,
                    .base_layer = 0,
                    .num_layers = info.resources.layers,
                },
            .image_offset = {0, 0, 0},
            .image_extent = level_size,
        };
        const Extent3D num_tiles = AdjustTileSize(level_size, tile_size);
        const Extent3D block =
            AdjustMipBlockSize(num_tiles, level_info.block, level, level_info.num_levels);
        const u32 stride_alignment = StrideAlignment(num_tiles, info.block, gob, bpp_log2);
        size_t guest_layer_offset = 0;

        for (s32 layer = 0; layer < info.resources.layers; ++layer) {
            const std::span<u8> dst = output.subspan(host_offset);
            const std::span<const u8> src = input.subspan(guest_offset + guest_layer_offset);
            UnswizzleTexture(dst, src, 1U << bpp_log2, num_tiles.width, num_tiles.height,
                             num_tiles.depth, block.height, block.depth, stride_alignment,
                             gpu_memory.UsesNativeTiling() && !info.maxwell_order);
            guest_layer_offset += layer_stride;
            host_offset += host_bytes_per_layer;
        }
        guest_offset += level_sizes[level];
    }
    return copies;
}

namespace {
// Room for `size` bytes, the earlier ones kept: a vector grows geometrically on its own, a
// scratch buffer's resize allocates exactly, so its capacity is doubled here (an upload appends
// thousands of runs).
void GrowRows(std::vector<u8>& output, size_t size) {
    output.resize(size);
}
void GrowRows(Common::ScratchBuffer<u8>& output, size_t size) {
    if (size > output.capacity()) {
        const size_t kept = output.size();
        output.resize((std::max)(size, output.capacity() * 2));
        output.resize(kept);
    }
    output.resize(size);
}

template <class Output>
boost::container::small_vector<BufferImageCopy, 16> UnswizzleImageRowsInto(
    Tegra::MemoryManager& gpu_memory, GPUVAddr gpu_addr, const ImageInfo& info,
    std::span<const std::pair<u64, u64>> dirty_ranges, Output& output) {
    const Nx2Perf::ScopedNs cc_ns{Nx2Perf::Counter::CcTexLayoutNs, Nx2Perf::enabled}; // copycensus
    boost::container::small_vector<BufferImageCopy, 16> copies;
    if (info.type != ImageType::e2D || info.size.depth != 1 || info.block.depth != 0 ||
        info.num_samples != 1 || dirty_ranges.empty()) {
        return copies;
    }
    const u32 bpp_log2 = BytesPerBlockLog2(info.format);
    const Extent2D tile_size = DefaultBlockSize(info.format);
    const LevelInfo level_info = MakeLevelInfo(info);
    const s32 num_levels = info.resources.levels;
    const std::array level_sizes = CalculateLevelSizes(level_info, num_levels);
    const Extent2D gob = GobSize(bpp_log2, info.block.height, info.tile_width_spacing);
    const u32 layer_stride =
        info.layer_stride != 0 ? info.layer_stride : CalculateLayerStride(info);
    // Tiles across one GOB (64 bytes). Runs of blocks are unswizzled one GOB aligned: tile width
    // spacing only pads the end of each block row.
    const u32 gob_tiles = 1U << (GOB_SIZE_X_SHIFT - bpp_log2);
    const u32 run_alignment = GOB_SIZE_X_SHIFT - bpp_log2;
    std::vector<u8> run;
    std::vector<bool> dirty_blocks;
    u32 level_offset = 0;
    for (s32 level = 0; level < num_levels; ++level) {
        const Extent3D level_size = AdjustMipSize(info.size, level);
        const Extent3D num_tiles = AdjustTileSize(level_size, tile_size);
        const Extent3D block =
            AdjustMipBlockSize(num_tiles, level_info.block, level, level_info.num_levels);
        // Each block (one GOB wide, GOB height << block height tall) is contiguous, and blocks are
        // stored left to right, one block row after the other.
        const u32 rows_per_band = GOB_SIZE_Y << block.height;
        const u32 block_bytes = GOB_SIZE << block.height;
        const u32 num_bands = Common::DivCeil(num_tiles.height, rows_per_band);
        const u32 stride_alignment = StrideAlignment(num_tiles, info.block, gob, bpp_log2);
        const u32 row_bytes = Common::AlignUpLog2(num_tiles.width, stride_alignment) << bpp_log2;
        const u32 blocks_per_band = Common::DivCeilLog2(row_bytes, GOB_SIZE_X_SHIFT);
        const u32 band_bytes = blocks_per_band * block_bytes;
        if (num_bands == 0 || u64{num_bands} * band_bytes > level_sizes[level]) {
            return {};
        }
        for (s32 layer = 0; layer < info.resources.layers; ++layer) {
            const u64 segment_begin = static_cast<u64>(layer) * layer_stride + level_offset;
            const u64 segment_end = segment_begin + u64{num_bands} * band_bytes;
            bool any = false;
            for (const auto& [begin, end] : dirty_ranges) {
                if (end <= segment_begin || begin >= segment_end) {
                    continue;
                }
                if (!any) {
                    dirty_blocks.assign(size_t{num_bands} * blocks_per_band, false);
                    any = true;
                }
                const u64 low = std::max(begin, segment_begin) - segment_begin;
                const u64 high = std::min(end, segment_end) - segment_begin;
                const u64 last = Common::DivCeil(high, u64{block_bytes});
                for (u64 index = low / block_bytes; index < last; ++index) {
                    dirty_blocks[index] = true;
                }
            }
            if (!any) {
                continue;
            }
            for (u32 band = 0; band < num_bands; ++band) {
                const u32 first_row = band * rows_per_band;
                const u32 tile_rows = std::min(rows_per_band, num_tiles.height - first_row);
                for (u32 first = 0; first < blocks_per_band;) {
                    if (!dirty_blocks[size_t{band} * blocks_per_band + first]) {
                        ++first;
                        continue;
                    }
                    u32 last = first;
                    while (last < blocks_per_band && dirty_blocks[size_t{band} * blocks_per_band + last]) {
                        ++last;
                    }
                    const u32 first_tile = first * gob_tiles;
                    if (first_tile >= num_tiles.width) {
                        break; // padding blocks past the image's width
                    }
                    // A run of consecutive blocks is laid out like an image that many GOBs wide.
                    const u32 run_tiles = (last - first) * gob_tiles;
                    const size_t guest_bytes = size_t{last - first} * block_bytes;
                    const u64 offset = segment_begin + u64{band} * band_bytes + u64{first} * block_bytes;
                    if constexpr (!std::is_same_v<Output, ImageRowPlan>) {
                        Nx2Perf::Add(Nx2Perf::Counter::CcTexDeswizzleBytes, guest_bytes);
                        run.resize(guest_bytes);
                        gpu_memory.ReadBlockUnsafe(gpu_addr + offset, run.data(), guest_bytes);
                    }
                    const size_t host_offset = output.size();
                    const size_t host_bytes = (size_t{tile_rows} * run_tiles) << bpp_log2;
                    if constexpr (std::is_same_v<Output, ImageRowPlan>) {
                        output.layout.bpp_log2 = bpp_log2;
                        output.layout.native = gpu_memory.UsesNativeTiling() && !info.maxwell_order;
                        output.layout.runs.push_back({offset, guest_bytes, run_tiles, tile_rows,
                                                      block.height});
                        output.layout.bytes += host_bytes;
                    } else {
                        GrowRows(output, host_offset + host_bytes);
                        Tegra::Texture::UnswizzleTexture(
                            std::span<u8>{output.data(), output.size()}.subspan(host_offset, host_bytes),
                            run, 1U << bpp_log2, run_tiles, tile_rows, 1, block.height, block.depth,
                            run_alignment, gpu_memory.UsesNativeTiling() && !info.maxwell_order);
                    }
                    const u32 x = first_tile * tile_size.width;
                    const u32 y = first_row * tile_size.height;
                    copies.push_back(BufferImageCopy{
                        .buffer_offset = host_offset,
                        .buffer_size = host_bytes,
                        .buffer_row_length = run_tiles * tile_size.width,
                        .buffer_image_height = tile_rows * tile_size.height,
                        .image_subresource =
                            {
                                .base_level = level,
                                .base_layer = layer,
                                .num_layers = 1,
                            },
                        .image_offset = {static_cast<s32>(x), static_cast<s32>(y), 0},
                        .image_extent = {std::min(run_tiles * tile_size.width, level_size.width - x),
                                         std::min(tile_rows * tile_size.height, level_size.height - y), 1},
                    });
                    first = last;
                }
            }
        }
        level_offset += level_sizes[level];
    }
    return copies;
}
} // namespace

boost::container::small_vector<BufferImageCopy, 16> UnswizzleImageRows(
    Tegra::MemoryManager& gpu_memory, GPUVAddr gpu_addr, const ImageInfo& info,
    std::span<const std::pair<u64, u64>> dirty_ranges, std::vector<u8>& output) {
    return UnswizzleImageRowsInto(gpu_memory, gpu_addr, info, dirty_ranges, output);
}

boost::container::small_vector<BufferImageCopy, 16> UnswizzleImageRows(
    Tegra::MemoryManager& gpu_memory, GPUVAddr gpu_addr, const ImageInfo& info,
    std::span<const std::pair<u64, u64>> dirty_ranges, Common::ScratchBuffer<u8>& output) {
    return UnswizzleImageRowsInto(gpu_memory, gpu_addr, info, dirty_ranges, output);
}

ImageRowPlan::Layout::~Layout() = default;

ImageRowPlan PlanImageRows(Tegra::MemoryManager& gpu_memory, GPUVAddr gpu_addr, const ImageInfo& info,
                           std::span<const std::pair<u64, u64>> dirty_ranges, bool in_setup,
                           Common::ScratchBuffer<u8>& scratch) {
    ImageRowPlan plan;
    // ReadBlockUnsafe can submit a pending direct writer. During draw/dispatch setup the
    // record window protects staging across a submit. Else keep the original read-before-
    // allocation path if writes are outstanding. Nothing here submits or waits explicitly.
    if (in_setup || !Common::Nx2Direct::g_pending_writes.load(std::memory_order_relaxed)) {
        plan.copies = UnswizzleImageRowsInto(gpu_memory, gpu_addr, info, dirty_ranges, plan);
        if (plan.size() <= (32U << 20) && (!plan.copies.empty() || plan.layout.runs.empty())) {
            return plan;
        }
        // A late unsupported mip, or expanding dirty spans to GOB boundaries put this batch
        // over the normal limit. Reproduce the original scratch path in either case.
        plan.layout.runs.clear();
    }
    plan.copies = UnswizzleImageRows(gpu_memory, gpu_addr, info, dirty_ranges, scratch);
    plan.layout.bytes = scratch.size();
    return plan;
}

void ExecuteImageRows(Tegra::MemoryManager& gpu_memory, GPUVAddr gpu_addr, const ImageRowPlan& plan,
                      const Common::ScratchBuffer<u8>& scratch, std::span<u8> output) {
    if (plan.layout.runs.empty()) {
        std::memcpy(output.data(), scratch.data(), scratch.size());
        return;
    }
    const Nx2Perf::ScopedNs cc_ns{Nx2Perf::Counter::CcTexLayoutNs, Nx2Perf::enabled};
    std::vector<u8> run;
    const u32 bpp_log2 = plan.layout.bpp_log2;
    for (size_t i = 0; i < plan.copies.size(); ++i) {
        const auto& row = plan.layout.runs[i];
        const auto& copy = plan.copies[i];
        Nx2Perf::Add(Nx2Perf::Counter::CcTexDeswizzleBytes, row.bytes);
        run.resize(row.bytes);
        gpu_memory.ReadBlockUnsafe(gpu_addr + row.offset, run.data(), row.bytes);
        Tegra::Texture::UnswizzleTexture(output.subspan(copy.buffer_offset, copy.buffer_size), run,
                                         1U << bpp_log2, row.tiles, row.rows, 1,
                                         row.block_height, 0, GOB_SIZE_X_SHIFT - bpp_log2,
                                         plan.layout.native);
    }
}

std::vector<LevelBands> ImageRowBands(const ImageInfo& info) {
    // (ImageRowRects' geometry, kept in step with it.)
    std::vector<LevelBands> bands;
    if (info.type != ImageType::e2D || info.size.depth != 1 || info.block.depth != 0 ||
        info.num_samples != 1) {
        return bands;
    }
    const u32 bpp_log2 = BytesPerBlockLog2(info.format);
    const Extent2D tile_size = DefaultBlockSize(info.format);
    const LevelInfo level_info = MakeLevelInfo(info);
    const s32 num_levels = info.resources.levels;
    const std::array level_sizes = CalculateLevelSizes(level_info, num_levels);
    const Extent2D gob = GobSize(bpp_log2, info.block.height, info.tile_width_spacing);
    const u32 gob_tiles = 1U << (GOB_SIZE_X_SHIFT - bpp_log2);
    u64 level_offset = 0;
    for (s32 level = 0; level < num_levels; level_offset += level_sizes[level], ++level) {
        const Extent3D level_size = AdjustMipSize(info.size, level);
        const Extent3D num_tiles = AdjustTileSize(level_size, tile_size);
        const Extent3D block =
            AdjustMipBlockSize(num_tiles, level_info.block, level, level_info.num_levels);
        const u32 rows_per_band = GOB_SIZE_Y << block.height;
        const u32 block_bytes = GOB_SIZE << block.height;
        const u32 num_bands = Common::DivCeil(num_tiles.height, rows_per_band);
        const u32 stride_alignment = StrideAlignment(num_tiles, info.block, gob, bpp_log2);
        const u32 row_bytes = Common::AlignUpLog2(num_tiles.width, stride_alignment) << bpp_log2;
        const u32 blocks_per_band = Common::DivCeilLog2(row_bytes, GOB_SIZE_X_SHIFT);
        const u64 band_bytes = u64{blocks_per_band} * block_bytes;
        if (num_bands == 0 || u64{num_bands} * band_bytes > level_sizes[level]) {
            return {};
        }
        bands.push_back({
            .offset = level_offset,
            .band_bytes = band_bytes,
            .block_bytes = block_bytes,
            .band_px = rows_per_band * tile_size.height,
            .block_px = gob_tiles * tile_size.width,
        });
    }
    return bands;
}

bool TileSpans::Span(u32 layer, u32 level, u32 x, u32 y, u64& begin, u64& end) const noexcept {
    const u32 guest_level = level + first_level;
    if (guest_level >= bands.size()) {
        return false;
    }
    const LevelBands& g = bands[guest_level];
    const u32 level_width = (std::max)(size.width >> guest_level, 1U);
    const u32 level_height = (std::max)(size.height >> guest_level, 1U);
    const u64 left = u64{x} * tile.width;
    const u64 top = u64{y} * tile.height;
    if (left >= level_width || top >= level_height) {
        return false;
    }
    const u64 right = (std::min<u64>)(left + tile.width, level_width);
    const u64 bottom = (std::min<u64>)(top + tile.height, level_height);
    const u64 layer_base = u64{layer} * layer_stride + g.offset;
    begin = layer_base + top / g.band_px * g.band_bytes + left / g.block_px * g.block_bytes;
    end = layer_base + (bottom - 1) / g.band_px * g.band_bytes +
          ((right - 1) / g.block_px + 1) * g.block_bytes;
    return begin < end;
}

void TileSpans::BandSpans(u32 layer, u32 level, u32 x, u32 y,
                          std::vector<std::pair<u64, u64>>& out) const {
    const u32 guest_level = level + first_level;
    if (guest_level >= bands.size()) {
        return;
    }
    const LevelBands& g = bands[guest_level];
    const u32 level_width = (std::max)(size.width >> guest_level, 1U);
    const u32 level_height = (std::max)(size.height >> guest_level, 1U);
    const u64 left = u64{x} * tile.width;
    const u64 top = u64{y} * tile.height;
    if (left >= level_width || top >= level_height) {
        return;
    }
    const u64 right = (std::min<u64>)(left + tile.width, level_width);
    const u64 bottom = (std::min<u64>)(top + tile.height, level_height);
    const u64 layer_base = u64{layer} * layer_stride + g.offset;
    const u64 first = left / g.block_px * g.block_bytes;
    const u64 last = ((right - 1) / g.block_px + 1) * g.block_bytes;
    for (u64 band = top / g.band_px; band <= (bottom - 1) / g.band_px; ++band) {
        out.emplace_back(layer_base + band * g.band_bytes + first,
                         layer_base + band * g.band_bytes + last);
    }
}

std::vector<ImageRect> ImageRowRects(const ImageInfo& info,
                                     std::span<const std::pair<u64, u64>> ranges,
                                     s32 first_level, bool inside) {
    // The geometry of UnswizzleImageRows (kept in step with it): blocks one GOB wide and
    // GOB height << block height tall, left to right in bands.
    std::vector<ImageRect> rects;
    if (info.type != ImageType::e2D || info.size.depth != 1 || info.block.depth != 0 ||
        info.num_samples != 1 || ranges.empty()) {
        return rects;
    }
    const u32 bpp_log2 = BytesPerBlockLog2(info.format);
    const Extent2D tile_size = DefaultBlockSize(info.format);
    const LevelInfo level_info = MakeLevelInfo(info);
    const s32 num_levels = info.resources.levels;
    const std::array level_sizes = CalculateLevelSizes(level_info, num_levels);
    const Extent2D gob = GobSize(bpp_log2, info.block.height, info.tile_width_spacing);
    const u32 layer_stride =
        info.layer_stride != 0 ? info.layer_stride : CalculateLayerStride(info);
    const u32 gob_tiles = 1U << (GOB_SIZE_X_SHIFT - bpp_log2);
    u32 level_offset = 0;
    for (s32 level = 0; level < num_levels; level_offset += level_sizes[level], ++level) {
        const Extent3D level_size = AdjustMipSize(info.size, level);
        const Extent3D num_tiles = AdjustTileSize(level_size, tile_size);
        const Extent3D block =
            AdjustMipBlockSize(num_tiles, level_info.block, level, level_info.num_levels);
        const u32 rows_per_band = GOB_SIZE_Y << block.height;
        const u32 block_bytes = GOB_SIZE << block.height;
        const u32 num_bands = Common::DivCeil(num_tiles.height, rows_per_band);
        const u32 stride_alignment = StrideAlignment(num_tiles, info.block, gob, bpp_log2);
        const u32 row_bytes = Common::AlignUpLog2(num_tiles.width, stride_alignment) << bpp_log2;
        const u32 blocks_per_band = Common::DivCeilLog2(row_bytes, GOB_SIZE_X_SHIFT);
        const u64 band_bytes = u64{blocks_per_band} * block_bytes;
        if (num_bands == 0 || u64{num_bands} * band_bytes > level_sizes[level]) {
            return {};
        }
        if (level < first_level) {
            continue;
        }
        for (s32 layer = 0; layer < info.resources.layers; ++layer) {
            const u64 segment_begin = static_cast<u64>(layer) * layer_stride + level_offset;
            const u64 segment_end = segment_begin + u64{num_bands} * band_bytes;
            auto it = std::ranges::lower_bound(
                ranges, segment_begin, {}, [](const auto& range) { return range.second; });
            for (; it != ranges.end() && it->first < segment_end; ++it) {
                if (it->second <= segment_begin) {
                    continue;
                }
                // The blocks [first, last) of the segment, band by band.
                const u64 low = (std::max)(it->first, segment_begin) - segment_begin;
                const u64 high = (std::min)(it->second, segment_end) - segment_begin;
                u64 first = inside ? Common::DivCeil(low, u64{block_bytes}) : low / block_bytes;
                const u64 last =
                    inside ? high / block_bytes : Common::DivCeil(high, u64{block_bytes});
                while (first < last) {
                    const u32 band = static_cast<u32>(first / blocks_per_band);
                    const u32 in_band = static_cast<u32>(first % blocks_per_band);
                    const u32 count = static_cast<u32>(
                        (std::min<u64>)(last - first, blocks_per_band - in_band));
                    first += count;
                    const u32 x = in_band * gob_tiles * tile_size.width;
                    const u32 y = band * rows_per_band * tile_size.height;
                    if (x >= level_size.width || y >= level_size.height) {
                        continue; // padding blocks past the level's width
                    }
                    const ImageRect rect{
                        .level = level,
                        .layer = layer,
                        .x = x,
                        .y = y,
                        .width = (std::min)(count * gob_tiles * tile_size.width,
                                            level_size.width - x),
                        .height = (std::min)(rows_per_band * tile_size.height,
                                             level_size.height - y),
                    };
                    // A range that goes on where the last one stopped in the band.
                    if (!rects.empty() && rects.back().level == level &&
                        rects.back().layer == layer && rects.back().y == y &&
                        rects.back().x + rects.back().width >= x) {
                        rects.back().width =
                            (std::max)(rects.back().width, x + rect.width - rects.back().x);
                    } else {
                        rects.push_back(rect);
                    }
                }
            }
        }
    }
    return rects;
}

void ConvertedLayout(const ImageInfo& info, std::span<BufferImageCopy> copies) {
    // Same offsets and sizes as ConvertImage below.
    const auto recompression = Settings::GetAstcRecompression();
    const bool astc = IsPixelFormatASTC(info.format);
    u64 output_offset = 0;
    for (BufferImageCopy& copy : copies) {
        const Extent3D mip_size = AdjustMipSize(info.size, copy.image_subresource.base_level);
        const u64 layers = static_cast<u64>(copy.image_subresource.num_layers) * copy.image_extent.depth;
        u64 size;
        if (astc && recompression == Settings::AstcRecompression::Uncompressed) {
            size = u64{copy.image_extent.width} * copy.image_extent.height * layers *
                   BytesPerBlock(PixelFormat::A8B8G8R8_UNORM);
        } else if (astc) {
            const u64 bpp_div =
                recompression == Settings::AstcRecompression::Bc1 || info.astc_opaque ? 2 : 1;
            size = u64{Common::AlignUp(copy.image_extent.width, 4U)} *
                   Common::AlignUp(copy.image_extent.height, 4U) * layers / bpp_div;
        } else {
            size = u64{copy.image_extent.width} * copy.image_extent.height * layers *
                   ConvertedBytesPerBlock(info.format);
        }
        copy.buffer_offset = output_offset;
        copy.buffer_size = size;
        copy.buffer_row_length = mip_size.width;
        copy.buffer_image_height = mip_size.height;
        output_offset += size;
    }
}

u32 Depth24FromFloat(float depth) noexcept {
    const double inside = depth >= 0.0f ? (std::min)(static_cast<double>(depth), 1.0) : 0.0; // (not a number: 0)
    return static_cast<u32>(std::llround(inside * 16777215.0));
}

float FloatFromDepth24(u32 bits) noexcept {
    return static_cast<float>(static_cast<double>(bits & 0xFFFFFF) / 16777215.0);
}

bool HoldsDepth24(const ImageBase& image) noexcept {
    return True(image.flags & ImageFlagBits::Depth24Float);
}

void Depth24FromFloats(std::span<u8> rows) noexcept {
    for (size_t i = 0; i + 4 <= rows.size(); i += 4) {
        float depth;
        std::memcpy(&depth, rows.data() + i, sizeof(depth));
        const u32 bits = Depth24FromFloat(depth);
        std::memcpy(rows.data() + i, &bits, sizeof(bits));
    }
}

void FloatsFromDepth24(std::span<u8> rows) noexcept {
    for (size_t i = 0; i + 4 <= rows.size(); i += 4) {
        u32 bits;
        std::memcpy(&bits, rows.data() + i, sizeof(bits));
        const float depth = FloatFromDepth24(bits);
        std::memcpy(rows.data() + i, &depth, sizeof(depth));
    }
}

void ConvertImage(std::span<const u8> input, const ImageInfo& info, std::span<u8> output,
                  std::span<BufferImageCopy> copies) {
    size_t output_offset = 0;
    Common::ScratchBuffer<u8> decode_scratch;

    const Extent2D tile_size = DefaultBlockSize(info.format);
    for (BufferImageCopy& copy : copies) {
        const u32 level = copy.image_subresource.base_level;
        const Extent3D mip_size = AdjustMipSize(info.size, level);
        ASSERT(copy.image_offset == Offset3D{});
        ASSERT(copy.image_subresource.base_layer == 0);
        ASSERT(copy.image_extent == mip_size);
        ASSERT(copy.buffer_row_length == Common::AlignUp(mip_size.width, tile_size.width));
        ASSERT(copy.buffer_image_height == Common::AlignUp(mip_size.height, tile_size.height));

        const auto input_offset = input.subspan(copy.buffer_offset);
        copy.buffer_offset = output_offset;

        const auto recompression_setting = Settings::GetAstcRecompression();
        const bool astc = IsPixelFormatASTC(info.format);

        if (astc && recompression_setting == Settings::AstcRecompression::Uncompressed) {
            Tegra::Texture::ASTC::Decompress(
                input_offset, copy.image_extent.width, copy.image_extent.height,
                copy.image_subresource.num_layers * copy.image_extent.depth, tile_size.width,
                tile_size.height, output.subspan(output_offset));

            output_offset += size_t{copy.image_extent.width} * copy.image_extent.height *
                             static_cast<u32>(copy.image_subresource.num_layers) *
                             BytesPerBlock(PixelFormat::A8B8G8R8_UNORM);
        } else if (astc) {
            // BC1 uses 0.5 bytes per texel
            // BC3 uses 1 byte per texel
            const bool bc1 =
                recompression_setting == Settings::AstcRecompression::Bc1 || info.astc_opaque;
            const auto compress =
                bc1 ? Tegra::Texture::BCN::CompressBC1 : Tegra::Texture::BCN::CompressBC3;
            const auto bpp_div = bc1 ? 2 : 1;

            const size_t plane_dim = size_t{copy.image_extent.width} * copy.image_extent.height;
            const size_t level_size = plane_dim * copy.image_extent.depth *
                                      static_cast<u32>(copy.image_subresource.num_layers) *
                                      BytesPerBlock(PixelFormat::A8B8G8R8_UNORM);
            decode_scratch.resize_destructive(level_size);

            Tegra::Texture::ASTC::Decompress(
                input_offset, copy.image_extent.width, copy.image_extent.height,
                copy.image_subresource.num_layers * copy.image_extent.depth, tile_size.width,
                tile_size.height, decode_scratch);

            compress(decode_scratch, copy.image_extent.width, copy.image_extent.height,
                     copy.image_subresource.num_layers * copy.image_extent.depth,
                     output.subspan(output_offset));

            const size_t aligned_plane_dim = size_t{Common::AlignUp(copy.image_extent.width, 4)} *
                                             Common::AlignUp(copy.image_extent.height, 4);

            copy.buffer_size = (aligned_plane_dim * copy.image_extent.depth *
                                static_cast<u32>(copy.image_subresource.num_layers)) /
                               bpp_div;
            output_offset += copy.buffer_size;
        } else {
            DecompressBCn(input_offset, output.subspan(output_offset), copy, info.format);
            output_offset += size_t{copy.image_extent.width} * copy.image_extent.height *
                             static_cast<u32>(copy.image_subresource.num_layers) *
                             ConvertedBytesPerBlock(info.format);
        }

        copy.buffer_row_length = mip_size.width;
        copy.buffer_image_height = mip_size.height;
    }
}

boost::container::small_vector<BufferImageCopy, 16> FullDownloadCopies(const ImageInfo& info) {
    const Extent3D size = info.size;
    const u32 bytes_per_block = BytesPerBlock(info.format);
    if (info.type == ImageType::Linear) {
        ASSERT(info.pitch % bytes_per_block == 0);
        return {{
            .buffer_offset = 0,
            .buffer_size = static_cast<size_t>(info.pitch) * size.height,
            .buffer_row_length = info.pitch / bytes_per_block,
            .buffer_image_height = size.height,
            .image_subresource =
                {
                    .base_level = 0,
                    .base_layer = 0,
                    .num_layers = 1,
                },
            .image_offset = {0, 0, 0},
            .image_extent = size,
        }};
    }

    const s32 num_layers = info.resources.layers;
    const s32 num_levels = info.resources.levels;
    const Extent2D tile_size = DefaultBlockSize(info.format);

    size_t host_offset = 0;

    boost::container::small_vector<BufferImageCopy, 16> copies(num_levels);
    for (s32 level = 0; level < num_levels; ++level) {
        const Extent3D level_size = AdjustMipSize(size, level);
        const u32 num_blocks_per_layer = NumBlocks(level_size, tile_size);
        const size_t host_bytes_per_level =
            size_t{num_blocks_per_layer} * bytes_per_block * static_cast<u32>(num_layers);
        copies[level] = BufferImageCopy{
            .buffer_offset = host_offset,
            .buffer_size = host_bytes_per_level,
            .buffer_row_length = level_size.width,
            .buffer_image_height = level_size.height,
            .image_subresource =
                {
                    .base_level = level,
                    .base_layer = 0,
                    .num_layers = info.resources.layers,
                },
            .image_offset = {0, 0, 0},
            .image_extent = level_size,
        };
        host_offset += host_bytes_per_level;
    }
    return copies;
}

Extent3D MipSize(Extent3D size, u32 level) {
    return AdjustMipSize(size, level);
}

Extent3D MipBlockSize(const ImageInfo& info, u32 level) {
    const LevelInfo level_info = MakeLevelInfo(info);
    const Extent2D tile_size = DefaultBlockSize(info.format);
    const Extent3D level_size = AdjustMipSize(info.size, level);
    const Extent3D num_tiles = AdjustTileSize(level_size, tile_size);
    return AdjustMipBlockSize(num_tiles, level_info.block, level, level_info.num_levels);
}

boost::container::small_vector<SwizzleParameters, 16> FullUploadSwizzles(const ImageInfo& info) {
    const Extent2D tile_size = DefaultBlockSize(info.format);
    if (info.type == ImageType::Linear) {
        return {SwizzleParameters{
            .num_tiles = AdjustTileSize(info.size, tile_size),
            .block = {},
            .buffer_offset = 0,
            .level = 0,
        }};
    }
    const LevelInfo level_info = MakeLevelInfo(info);
    const Extent3D size = info.size;
    const s32 num_levels = info.resources.levels;

    u32 guest_offset = 0;
    boost::container::small_vector<SwizzleParameters, 16> params(num_levels);
    for (s32 level = 0; level < num_levels; ++level) {
        const Extent3D level_size = AdjustMipSize(size, level);
        const Extent3D num_tiles = AdjustTileSize(level_size, tile_size);
        const Extent3D block =
            AdjustMipBlockSize(num_tiles, level_info.block, level, level_info.num_levels);
        params[level] = SwizzleParameters{
            .num_tiles = num_tiles,
            .block = block,
            .buffer_offset = guest_offset,
            .level = level,
        };
        guest_offset += CalculateLevelSize(level_info, level);
    }
    return params;
}

// The two aliases name the same backing. Return only bytes reached by the
// copied source blocks, never the aligned allocation or neighboring depth slices.
// Byte-walk reference, used only at boot in either build.
static CopySpans WalkCopySpans(const ImageInfo& info, u64 base, u64 begin, u64 end,
                       std::span<const ImageCopy> copies, bool block_units, s32 src_trim) {
    CopySpans spans;
    if (begin >= end || copies.empty()) return spans;
    const auto emit = [&](u64 lo, u64 hi) {
        lo = (std::max)(lo, begin);
        hi = (std::min)(hi, end);
        if (hi <= lo) return;
        if (!spans.empty() && spans.back().second == lo) spans.back().second = hi;
        else spans.emplace_back(lo, hi);
    };
    const auto levels = FullUploadSwizzles(info);
    const u32 bpp = BytesPerBlock(info.format);
    const auto tile = block_units ? Extent2D{1, 1} : DefaultBlockSize(info.format);
    const u64 layer_stride = info.resources.layers == 1 ? 0 :
        (info.layer_stride ? info.layer_stride : CalculateLayerStride(info));
    for (const auto& copy : copies) {
        const auto& sub = copy.src_subresource;
        const s32 guest_level = sub.base_level + src_trim;
        const auto& level = levels[guest_level];
        const auto& size = level.num_tiles;
        const auto& start = copy.src_offset;
        const u32 x0 = static_cast<u32>(start.x) / tile.width * bpp;
        const u32 y0 = static_cast<u32>(start.y) / tile.height;
        const u32 x1 = (std::min)(size.width, Common::DivCeil(start.x + copy.extent.width, tile.width)) * bpp;
        const u32 y1 = (std::min)(size.height, Common::DivCeil(start.y + copy.extent.height, tile.height));
        const u32 z1 = (std::min)(size.depth, start.z + copy.extent.depth);
        if (info.type == ImageType::Linear) {
            for (u32 y = y0; y < y1; ++y) emit(base + y * info.pitch + x0, base + y * info.pitch + x1);
            continue;
        }
        const u32 bh = level.block.height, bd = level.block.depth;
        const u64 stride = Common::AlignUpLog2(size.width, CalculateSwizzleStrideAlignment(info, guest_level)) * bpp;
        const u64 row = ((stride + 63) / 64) << (9 + bh + bd);
        const u64 plane = Common::DivCeilLog2(size.height, bh + 3) * row;
        for (s32 layer = sub.base_layer; layer < sub.base_layer + sub.num_layers; ++layer) {
            const u64 origin = base + layer * layer_stride + level.buffer_offset;
            for (u32 z = start.z; z < z1; ++z) {
                const u64 slice = origin + (z >> bd) * plane + (u64{z & ((1U << bd) - 1)} << (9 + bh));
                // Full GOB-aligned rows are contiguous when depth is not interleaved.
                if (!bd && !x0 && x1 == stride && !(y0 % (8U << bh)) && !(y1 % (8U << bh))) {
                    emit(slice + (y0 >> (3 + bh)) * row, slice + (y1 >> (3 + bh)) * row);
                    continue;
                }
                for (u32 band = y0 >> (bh + 3); band < Common::DivCeilLog2(y1, bh + 3); ++band) {
                    for (u32 col = x0 >> 6; col < (x1 + 63) / 64; ++col) {
                        const u64 block = slice + band * row + (u64{col} << (9 + bh + bd));
                        for (u32 g = 0; g < (1U << bh); ++g) {
                            const u32 x = col * 64, y = ((band << bh) + g) * 8;
                            if (y + 8 <= y0 || y >= y1) continue;
                            const u64 gob = block + g * 512;
                            if (x >= x0 && x + 64 <= x1 && y >= y0 && y + 8 <= y1) {
                                emit(gob, gob + 512);
                                continue;
                            }
                            // Same within-GOB permutation as SwizzleTexture, inverted
                            // only at a partial edge (native tiling swaps bits 5/6).
                            for (u32 offset = 0; offset < 512; ++offset) {
                                const u32 swap = info.native_tiling && !info.maxwell_order ? ((offset >> 5) ^ (offset >> 6)) & 1 : 0;
                                const u32 b = offset ^ (swap * 96);
                                const u32 px = x + ((b & 15) | ((b >> 1) & 16) | ((b >> 3) & 32));
                                const u32 py = y + (((b >> 4) & 1) | ((b >> 5) & 6));
                                if (px >= x0 && px < x1 && py >= y0 && py < y1) emit(gob + offset, gob + offset + 1);
                            }
                        }
                    }
                }
            }
        }
    }
    return spans;
}

namespace {
// Relative to a single layer/depth slice. No addresses, lifetimes or ownership
// enter this cache. The same geometry recurs across fresh join destinations.
struct CopyRect {
    u64 row;
    u32 bh, bd, x0, x1, y0, y1;
    bool native;
    bool operator==(const CopyRect&) const = default;
};

void BuildRect(const CopyRect& r, CopySpans& out) {
    const auto emit = [&](u64 lo, u64 hi) {
        if (!out.empty() && out.back().second == lo) out.back().second = hi;
        else out.emplace_back(lo, hi);
    };
    const u32 height = 8U << r.bh;
    const u32 shift = 9 + r.bh + r.bd;
    const auto edge = [&](u64 gob, u32 x, u32 y) {
        // Each physical sector is a contiguous 16-byte horizontal interval.
        // Native tiling exchanges address bits 5/6 (sector bits 1/2).
        for (u32 s = 0; s < 32; ++s) {
            const u32 b = r.native ? (s & ~6U) | ((s & 2) << 1) | ((s & 4) >> 1) : s;
            const u32 py = y + ((b & 1) | ((b >> 1) & 6));
            if (py < r.y0 || py >= r.y1) continue;
            const u32 px = x + ((b & 2) << 3) + ((b & 16) << 1);
            const u32 lo = (std::max)(r.x0, px), hi = (std::min)(r.x1, px + 16);
            if (lo < hi) emit(gob + s * 16 + (lo - px), gob + s * 16 + (hi - px));
        }
    };
    const u32 last = (r.y1 - 1) / height;
    for (u32 band = r.y0 / height; band <= last; ++band) {
        const u32 y = band * height;
        const u32 top = (std::max)(y, r.y0), bottom = (std::min)(y + height, r.y1);
        const u64 row = band * r.row;
        for (u32 col = r.x0 / 64; col <= (r.x1 - 1) / 64;) {
            const u32 x = col * 64;
            const u64 block = row + (u64{col} << shift);
            if (x >= r.x0 && x + 64 <= r.x1) {
                // An entire band of non-interleaved columns is contiguous.
                if (!r.bd && top == y && bottom == y + height) {
                    col = r.x1 / 64;
                    emit(block, row + (u64{col} << shift));
                    continue;
                }
                const u32 first = (top - y + 7) / 8, stop = (bottom - y) / 8;
                if (top % 8) edge(block + (first - 1) * 512, x, top & ~7U);
                if (first < stop) emit(block + first * 512, block + stop * 512);
                if (bottom % 8 && stop >= first) edge(block + stop * 512, x, bottom & ~7U);
            } else {
                for (u32 g = (top - y) / 8; g <= (bottom - y - 1) / 8; ++g)
                    edge(block + g * 512, x, y + g * 8);
            }
            ++col;
        }
    }
}

const CopySpans& RectSpans(const CopyRect& key, CopySpans& scratch) {
    struct Cached {
        CopyRect key{};
        CopySpans spans;
    };
    thread_local std::array<Cached, 16> cache;
    thread_local size_t next{};
    for (const auto& entry : cache)
        if (entry.key == key) return entry.spans;
    scratch.clear();
    BuildRect(key, scratch);
    // Do not retain oversized geometry or a prior scratch allocation.
    // The clipped HD case has about 1,880 runs. Retain the immutable geometry, never
    // image addresses, across demand windows. The cache remains bounded to 16 shapes.
    if (scratch.capacity() > 4096) return scratch;
    auto& entry = cache[next++ % cache.size()];
    entry.spans = std::move(scratch);
    entry.key = key;
    return entry.spans;
}
} // namespace

CopySpans CohCopySpans(const ImageInfo& info, u64 base, u64 begin, u64 end,
                       std::span<const ImageCopy> copies, bool block_units, s32 src_trim) {
    CopySpans spans;
    if (begin >= end || copies.empty()) return spans;
    const auto emit = [&](u64 lo, u64 hi) {
        lo = (std::max)(lo, begin);
        hi = (std::min)(hi, end);
        if (hi <= lo) return;
        if (!spans.empty() && spans.back().second == lo) spans.back().second = hi;
        else spans.emplace_back(lo, hi);
    };
    const auto levels = FullUploadSwizzles(info);
    const u32 bpp = BytesPerBlock(info.format);
    const auto tile = block_units ? Extent2D{1, 1} : DefaultBlockSize(info.format);
    const u64 layer_stride = info.resources.layers == 1 ? 0 :
        (info.layer_stride ? info.layer_stride : CalculateLayerStride(info));
    for (const auto& copy : copies) {
        const auto& sub = copy.src_subresource;
        const s32 mip = sub.base_level + src_trim;
        const auto& level = levels[mip];
        const auto& size = level.num_tiles;
        const auto& start = copy.src_offset;
        const u32 x0 = static_cast<u32>(start.x) / tile.width * bpp;
        const u32 y0 = static_cast<u32>(start.y) / tile.height;
        const u32 x1 = (std::min)(size.width, Common::DivCeil(start.x + copy.extent.width, tile.width)) * bpp;
        const u32 y1 = (std::min)(size.height, Common::DivCeil(start.y + copy.extent.height, tile.height));
        if (x0 >= x1 || y0 >= y1) continue;
        if (info.type == ImageType::Linear) {
            if (x0 == 0 && x1 == info.pitch) emit(base + y0 * info.pitch, base + y1 * info.pitch);
            else for (u32 y = y0; y < y1; ++y) emit(base + y * info.pitch + x0, base + y * info.pitch + x1);
            continue;
        }
        const u32 bh = level.block.height, bd = level.block.depth;
        const u64 stride = Common::AlignUpLog2(size.width, CalculateSwizzleStrideAlignment(info, mip)) * bpp;
        const u64 row = ((stride + 63) / 64) << (9 + bh + bd);
        const u64 plane = Common::DivCeilLog2(size.height, bh + 3) * row;
        const u32 z1 = (std::min)(size.depth, start.z + copy.extent.depth);
        CopySpans scratch;
        const auto& rect = RectSpans({row, bh, bd, x0, x1, y0, y1, info.native_tiling && !info.maxwell_order}, scratch);
        for (s32 layer = sub.base_layer; layer < sub.base_layer + sub.num_layers; ++layer) {
            const u64 origin = base + layer * layer_stride + level.buffer_offset;
            for (u32 z = start.z; z < z1; ++z) {
                const u64 slice = origin + (z >> bd) * plane + (u64{z & ((1U << bd) - 1)} << (9 + bh));
                if (slice >= end || rect.empty() || slice + rect.back().second <= begin) continue;
                // Runs within one physical slice are sorted; layers and depth slices
                // themselves need not be. Preserve the outer copy order, including ties.
                auto it = rect.begin();
                if (slice < begin) {
                    it = std::upper_bound(it, rect.end(), begin - slice,
                                          [](u64 value, auto run) { return value < run.second; });
                }
                if (spans.empty() && slice + rect.back().second <= end &&
                    static_cast<size_t>(rect.end() - it) > spans.capacity())
                    spans.reserve(rect.end() - it);
                for (; it != rect.end() && slice + it->first < end; ++it)
                    emit(slice + it->first, slice + it->second);
            }
        }
    }
    return spans;
}

CopyPlaces CohCopyPlaces(const ImageInfo& from, u64 from_base, u64 from_size, s32 from_trim, const ImageInfo& to, u64 to_base, u64 to_size, s32 to_trim,
                         std::span<const ImageCopy> copies, bool block_units) {
    CopyPlaces places;
    const std::array infos{&from, &to};
    const std::array swizzles{FullUploadSwizzles(from), FullUploadSwizzles(to)};
    const u32 bpp = BytesPerBlock(from.format);
    const auto native = [](const ImageInfo& info) { return info.native_tiling && !info.maxwell_order; };
    const bool alike = bpp == BytesPerBlock(to.format) && from.type != ImageType::Linear && to.type != ImageType::Linear && native(from) == native(to);
    const auto put = [](CopySpans& spans, u64 lo, u64 hi) {
        if (!spans.empty() && spans.back().second == lo) spans.back().second = hi;
        else spans.emplace_back(lo, hi);
    };
    for (const ImageCopy& copy : copies) {
        ImageCopy back = copy;
        back.src_subresource = copy.dst_subresource;
        back.src_offset = copy.dst_offset;
        CopySpans target = CohCopySpans(to, to_base, to_base, to_base + to_size, {&back, 1}, block_units, to_trim);
        std::ranges::sort(target);
        struct Side { // where a GOB of the rectangle is, by its column, row and slice
            u64 origin{}, stride{}, row{}, plane{};
            u32 bh{}, bd{}, x{}, y{}, z{}, width{}, height{};
        };
        std::array<Side, 2> sides;
        bool known = alike;
        for (size_t i = 0; i < 2 && known; ++i) {
            const ImageInfo& info = *infos[i];
            const auto& sub = i == 0 ? copy.src_subresource : copy.dst_subresource;
            const auto& at = i == 0 ? copy.src_offset : copy.dst_offset;
            const s32 mip = sub.base_level + (i == 0 ? from_trim : to_trim);
            if (mip < 0 || mip >= info.resources.levels) {
                known = false;
                break;
            }
            const auto& level = swizzles[i][mip];
            const auto tile = block_units ? Extent2D{1, 1} : DefaultBlockSize(info.format);
            Side& s = sides[i];
            s.stride = info.resources.layers == 1 ? 0 : info.layer_stride ? info.layer_stride : CalculateLayerStride(info);
            s.origin = (i == 0 ? from_base : to_base) + sub.base_layer * s.stride + level.buffer_offset;
            s.bh = level.block.height, s.bd = level.block.depth;
            s.row = (((Common::AlignUpLog2(level.num_tiles.width, CalculateSwizzleStrideAlignment(info, mip)) * u64{bpp}) + 63) / 64) << (9 + s.bh + s.bd);
            s.plane = Common::DivCeilLog2(level.num_tiles.height, s.bh + 3) * s.row;
            s.x = static_cast<u32>(at.x) / tile.width * bpp, s.y = static_cast<u32>(at.y) / tile.height, s.z = static_cast<u32>(at.z);
            s.width = (std::min)(level.num_tiles.width, Common::DivCeil(at.x + copy.extent.width, tile.width)) * bpp;
            s.height = (std::min)(level.num_tiles.height, Common::DivCeil(at.y + copy.extent.height, tile.height));
        }
        // (at another place within a GOB nothing stays where it was, but for what repeats: taken as nothing)
        known = known && sides[0].x % 64 == sides[1].x % 64 && sides[0].y % 8 == sides[1].y % 8;
        CopySpans gobs; // of the target, at the source's own address
        if (known) {
            const Side &s = sides[0], &t = sides[1];
            const auto gob = [](const Side& side, s32 layer, u32 z, u32 col, u32 band) {
                return side.origin + layer * side.stride + (u64{z} >> side.bd) * side.plane + (u64{z & ((1U << side.bd) - 1)} << (9 + side.bh)) + (u64{band} >> side.bh) * side.row +
                       (u64{col} << (9 + side.bh + side.bd)) + (u64{band & ((1U << side.bh) - 1)} << 9);
            };
            const u32 cols = t.width > t.x ? (t.width - 1) / 64 - t.x / 64 + 1 : 0, bands = t.height > t.y ? (t.height - 1) / 8 - t.y / 8 + 1 : 0;
            for (s32 layer = 0; layer < copy.dst_subresource.num_layers; ++layer) {
                for (u32 z = 0; z < copy.extent.depth; ++z) {
                    for (u32 col = 0; col < cols; ++col) {
                        for (u32 band = 0; band < bands; ++band) {
                            const u64 there = gob(t, layer, t.z + z, t.x / 64 + col, t.y / 8 + band);
                            const bool in_source = (s.x / 64 + col) * 64 < s.width && (s.y / 8 + band) * 8 < s.height;
                            if (in_source && gob(s, layer, s.z + z, s.x / 64 + col, s.y / 8 + band) == there && there < from_base + from_size) gobs.emplace_back(there, there + 512);
                        }
                    }
                }
            }
            std::ranges::sort(gobs);
        }
        auto next = gobs.begin();
        for (const auto& [lo, hi] : target) {
            u64 at = lo;
            while (next != gobs.end() && next->second <= lo) ++next;
            for (auto g = next; g != gobs.end() && g->first < hi; ++g) {
                const u64 a = (std::max)(at, g->first), b = (std::min)(hi, g->second);
                if (a >= b) continue;
                if (at < a) put(places.other, at, a);
                put(places.same, a, b);
                at = b;
            }
            if (at < hi) put(places.other, at, hi);
        }
    }
    return places;
}

bool CohCopySpansSelfTest() {
    // A one-GOB layer must land at the second layer's offset even when
    // the descriptor leaves the stride implicit. Reject the old empty clip:
    // two empty lists are not evidence that the full-layer copy worked.
    ImageInfo array{};
    array.type = ImageType::e2D;
    array.format = PixelFormat::A8B8G8R8_UNORM;
    array.size = {16, 8, 1};
    array.resources.layers = 2;
    const std::array second{ImageCopy{.src_subresource = {.base_layer = 1}, .extent = array.size}};
    const auto at_offset = [&](u64 length, u64 offset) {
        const auto spans = CohCopySpans(array, 0, 0, length, second, false);
        return spans.size() == 1 && spans.front().first == offset && spans.front().second == offset + 512;
    };
    if (!at_offset(1024, 512) || at_offset(0, 512) || at_offset(1024, 0)) return false;
    array.layer_stride = 1024;
    if (!at_offset(2048, 1024)) return false;

    // Fixed seed; require exact order and boundaries, not only total coverage.
    u32 seed = 0xce51a7;
    const auto pick = [&](u32 n) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed % n;
    };
    constexpr std::array formats{PixelFormat::R8_UNORM, PixelFormat::R16_UNORM,
        PixelFormat::A8B8G8R8_UNORM, PixelFormat::R16G16B16A16_UINT, PixelFormat::BC4_UNORM};
    for (u32 test = 0; test < 384; ++test) {
        ImageInfo info{};
        const bool linear = test % 13 == 0, volume = !linear && test % 3 == 0;
        info.type = linear ? ImageType::Linear : volume ? ImageType::e3D : ImageType::e2D;
        info.format = linear ? formats[2] : formats[pick(formats.size())];
        info.size = {16 + pick(194), 8 + pick(130), volume ? 2 + pick(7) : 1};
        info.native_tiling = pick(2) != 0;
        info.resources.levels = linear ? 1 : 1 + pick(3);
        info.resources.layers = volume || linear ? 1 : 1 + pick(3);
        if (linear) info.pitch = info.size.width * 4 + pick(17);
        else info.block = {0, pick(5), volume ? pick(4) : 0};
        const bool blocks = pick(2) != 0;
        const s32 trim = pick(info.resources.levels);
        std::array<ImageCopy, 2> copies{};
        for (auto& copy : copies) {
            auto& sub = copy.src_subresource;
            const s32 level = trim + pick(info.resources.levels - trim);
            sub.base_level = level - trim;
            sub.base_layer = pick(info.resources.layers);
            sub.num_layers = 1 + pick(info.resources.layers - sub.base_layer);
            auto limit = AdjustMipSize(info.size, level);
            if (blocks) limit = AdjustTileSize(limit, DefaultBlockSize(info.format));
            const u32 x = pick(limit.width), y = pick(limit.height), z = pick(limit.depth);
            copy.src_offset = {s32(x), s32(y), s32(z)};
            copy.extent = {1 + pick(limit.width - x), 1 + pick(limit.height - y),
                           1 + pick(limit.depth - z)};
            if (test % 4 == 0) {
                copy.src_offset = {};
                copy.extent = limit;
            }
        }
        // Guest size requires a materialized array pitch. Keep the copy input
        // implicit, but use the normalized layout for sizing and the oracle.
        auto layout = info;
        if (layout.resources.layers > 1) {
            layout.layer_stride = CalculateLayerStride(layout);
            if (!layout.layer_stride) return false;
        }
        const u64 length = CalculateGuestSizeInBytes(layout);
        if (!length) return false;
        for (u64 base : {u64{0x10000}, u64{0x234567}}) {
            const u64 lo = base == 0x10000 ? base : base + pick(length);
            const u64 hi = base == 0x10000 ? base + length : lo + 1 + pick(base + length - lo);
            const auto actual = CohCopySpans(info, base, lo, hi, copies, blocks, trim);
            if (base == 0x10000 && actual.empty()) return false;
            if (actual != WalkCopySpans(layout, base, lo, hi, copies, blocks, trim)) return false;
        }
    }
    return true;
}

bool SwizzleImage(Tegra::MemoryManager& gpu_memory, GPUVAddr gpu_addr, const ImageInfo& info,
                  std::span<const BufferImageCopy> copies, std::span<const u8> memory,
                  Common::ScratchBuffer<u8>& tmp_buffer, std::span<const BookLanding::Ticket> tickets,
                  const ImagePages* pages, std::vector<std::pair<u64, u64>>* refused, bool depth24) {
    SpanCheck check{tickets, pages, {}, {}, depth24, refused};
    std::vector<u8> integers;
    if (depth24 && check.On()) {
        // (only this image's rows: behind them can lie those of the rest of a batch)
        const auto own = memory.first((std::min)(memory.size(), static_cast<size_t>(CalculateUnswizzledSizeBytes(info))));
        integers.assign(own.begin(), own.end());
        Depth24FromFloats(integers);
        memory = integers;
    }
    if (info.maxwell_order) {
        for (const auto& ticket : tickets) {
            BookLanding::MarkTicketMaxwell(ticket); // its landing writes Maxwell order: no native mark
        }
    }
    if (check.On()) {
        check.reference.resize(CalculateGuestSizeInBytes(info));
        if (info.type != ImageType::Linear) {
            // Swizzle coverage through the exact same native/non-native tiling. Padding is
            // never a write, even if its value happens to match a texel or the old backing.
            const std::vector<u8> texels(CalculateUnswizzledSizeBytes(info), 1);
            check.footprint.resize(check.reference.size());
            SwizzleImageToSpan(info, copies, texels, check.footprint,
                               gpu_memory.UsesNativeTiling() && !info.maxwell_order);
        }
        SwizzleImageToSpan(info, copies, memory, check.reference,
                           gpu_memory.UsesNativeTiling() && !info.maxwell_order);
    }
    const bool is_pitch_linear = info.type == ImageType::Linear;
    for (const BufferImageCopy& copy : copies) {
        if (is_pitch_linear) {
            SwizzlePitchLinearImage(gpu_memory, gpu_addr, info, copy, memory, check);
        } else {
            SwizzleBlockLinearImage(gpu_memory, gpu_addr, info, copy, memory, tmp_buffer, check);
        }
    }
    // Guest memory changed with no packet of the draw prep front saying so (EDEN_NX2_UBO_TAGS).
    if (Nx2Perf::ubo_tags != Nx2Perf::AbMode::Off) {
        UboTags::guest_writebacks.fetch_add(1, std::memory_order_release);
    }
    return true; // What did not land was not awaited. The book alone tracks what is still due.
}

void SwizzleImageToSpan(const ImageInfo& info, std::span<const BufferImageCopy> copies,
                        std::span<const u8> memory, std::span<u8> guest, bool native_tiling) {
    const bool is_pitch_linear = info.type == ImageType::Linear;
    for (const BufferImageCopy& copy : copies) {
        if (is_pitch_linear) {
            SwizzlePitchLinearRows(info, copy, memory,
                                   [&](u32 guest_offset, const u8* bytes, u32 size) {
                                       ASSERT(size_t{guest_offset} + size <= guest.size());
                                       std::memcpy(guest.data() + guest_offset, bytes, size);
                                   });
        } else {
            SwizzleBlockLinearLayers(
                info, copy, memory, native_tiling,
                [&](size_t guest_offset, size_t subresource_size, auto&& fill) {
                    fill(guest.subspan(guest_offset, subresource_size));
                });
        }
    }
}

boost::container::small_vector<BufferImageCopy, 16> UnswizzleImageFromSpan(
    Tegra::MemoryManager& gpu_memory, const ImageInfo& info, std::span<const u8> guest,
    std::span<u8> output) {
    if (info.type != ImageType::Linear) {
        // (the block-linear path takes its bytes from the span already; the address is unused)
        return UnswizzleImage(gpu_memory, 0, info, guest, output);
    }
    // UnswizzleImage's pitch-linear path with the span in place of its guest memory read
    const size_t guest_size_bytes = guest.size_bytes();
    ASSERT(output.size_bytes() >= guest_size_bytes);
    std::memcpy(output.data(), guest.data(), guest_size_bytes);
    const u32 bpp_log2 = BytesPerBlockLog2(info.format);
    const Extent2D tile_size = DefaultBlockSize(info.format);
    return {{
        .buffer_offset = 0,
        .buffer_size = guest_size_bytes,
        .buffer_row_length = info.pitch * tile_size.width >> bpp_log2,
        .buffer_image_height = info.size.height,
        .image_subresource =
            {
                .base_level = 0,
                .base_layer = 0,
                .num_layers = 1,
            },
        .image_offset = {0, 0, 0},
        .image_extent = info.size,
    }};
}

bool ScaledImageFits(const ImageInfo& info, const Settings::ResolutionScalingInfo& resolution,
                     u32 max_extent) noexcept {
    const auto [samples_x, samples_y] = SamplesLog2(info.num_samples);
    const u32 width = resolution.ScaleUp(info.size.width) >> samples_x;
    const u32 height =
        (info.type == ImageType::e2D ? resolution.ScaleUp(info.size.height) : info.size.height) >>
        samples_y;
    return width <= max_extent && height <= max_extent;
}

bool IsBlockLinearSizeCompatible(const ImageInfo& lhs, const ImageInfo& rhs, u32 lhs_level,
                                 u32 rhs_level, bool strict_size) noexcept {
    ASSERT(lhs.type != ImageType::Linear);
    ASSERT(rhs.type != ImageType::Linear);
    if (strict_size) {
        const Extent3D lhs_size = AdjustMipSize(lhs.size, lhs_level);
        const Extent3D rhs_size = AdjustMipSize(rhs.size, rhs_level);
        return lhs_size.width == rhs_size.width && lhs_size.height == rhs_size.height;
    } else {
        const Extent3D lhs_size = BlockLinearAlignedSize(lhs, lhs_level);
        const Extent3D rhs_size = BlockLinearAlignedSize(rhs, rhs_level);
        return lhs_size.width == rhs_size.width && lhs_size.height == rhs_size.height;
    }
}

bool IsBlockLinearSizeCompatibleBPPRelaxed(const ImageInfo& lhs, const ImageInfo& rhs,
                                           u32 lhs_level, u32 rhs_level) noexcept {
    ASSERT(lhs.type != ImageType::Linear);
    ASSERT(rhs.type != ImageType::Linear);
    const auto lhs_bpp = BytesPerBlock(lhs.format);
    const auto rhs_bpp = BytesPerBlock(rhs.format);
    const Extent3D lhs_size = AdjustMipSize(lhs.size, lhs_level);
    const Extent3D rhs_size = AdjustMipSize(rhs.size, rhs_level);
    return Common::AlignUpLog2(lhs_size.width * lhs_bpp, GOB_SIZE_X_SHIFT) ==
               Common::AlignUpLog2(rhs_size.width * rhs_bpp, GOB_SIZE_X_SHIFT) &&
           Common::AlignUpLog2(lhs_size.height, GOB_SIZE_Y_SHIFT) ==
               Common::AlignUpLog2(rhs_size.height, GOB_SIZE_Y_SHIFT);
}

bool IsPitchLinearSameSize(const ImageInfo& lhs, const ImageInfo& rhs, bool strict_size) noexcept {
    ASSERT(lhs.type == ImageType::Linear);
    ASSERT(rhs.type == ImageType::Linear);
    if (strict_size) {
        return lhs.size.width == rhs.size.width && lhs.size.height == rhs.size.height;
    } else {
        const Extent2D lhs_size = PitchLinearAlignedSize(lhs);
        const Extent2D rhs_size = PitchLinearAlignedSize(rhs);
        return lhs_size == rhs_size;
    }
}

std::optional<OverlapResult> ResolveOverlap(const ImageInfo& new_info, GPUVAddr gpu_addr,
                                            const ImageBase& overlap, bool strict_size, bool broken_views, bool native_bgr) {
    ASSERT(new_info.type != ImageType::Linear);
    ASSERT(overlap.info.type != ImageType::Linear);
    if (!IsLayerStrideCompatible(new_info, overlap.info)) {
        return std::nullopt;
    }
    if (!IsViewCompatible(overlap.info.format, new_info.format, broken_views, native_bgr)) {
        return std::nullopt;
    }
    if (gpu_addr == overlap.gpu_addr) {
        const std::optional solution = ResolveOverlapEqualAddress(new_info, overlap, strict_size);
        if (!solution) {
            return std::nullopt;
        }
        return OverlapResult{
            .gpu_addr = gpu_addr,
            .resources = *solution,
        };
    }
    if (overlap.gpu_addr > gpu_addr) {
        return ResolveOverlapRightAddress(new_info, gpu_addr, overlap, strict_size);
    }
    // if overlap.gpu_addr < gpu_addr
    return ResolveOverlapLeftAddress(new_info, gpu_addr, overlap, strict_size);
}

bool IsLayerStrideCompatible(const ImageInfo& lhs, const ImageInfo& rhs) {
    // If either of the layer strides is zero, we can assume they are compatible
    // These images generally come from rendertargets
    if (lhs.layer_stride == 0) {
        return true;
    }
    if (rhs.layer_stride == 0) {
        return true;
    }
    // It's definitely compatible if the layer stride matches
    if (lhs.layer_stride == rhs.layer_stride) {
        return true;
    }
    // Although we also have to compare for cases where it can be unaligned
    // This can happen if the image doesn't have layers, so the stride is not aligned
    if (lhs.maybe_unaligned_layer_stride == rhs.maybe_unaligned_layer_stride) {
        return true;
    }
    return false;
}

std::optional<SubresourceBase> FindSubresource(const ImageInfo& candidate, const ImageBase& image,
                                               GPUVAddr candidate_addr, RelaxedOptions options,
                                               bool broken_views, bool native_bgr) {
    const std::optional<SubresourceBase> base = image.TryFindBase(candidate_addr);
    if (!base) {
        return std::nullopt;
    }
    const ImageInfo& existing = image.info;
    if (True(options & RelaxedOptions::Format)) {
        // Format checking is relaxed, but we still have to check for matching bytes per block.
        // This avoids creating a view for blits on UE4 titles where formats with different bytes
        // per block are aliased.
        if (BytesPerBlock(existing.format) != BytesPerBlock(candidate.format)) {
            return std::nullopt;
        }
    } else {
        // Format compatibility is not relaxed, ensure we are creating a view on a compatible format
        if (!IsViewCompatible(existing.format, candidate.format, broken_views, native_bgr)) {
            return std::nullopt;
        }
    }
    if (!IsLayerStrideCompatible(existing, candidate)) {
        return std::nullopt;
    }
    if (existing.type != candidate.type) {
        return std::nullopt;
    }
    if (False(options & RelaxedOptions::Samples) && existing.num_samples != candidate.num_samples) {
        return std::nullopt;
    }
    if (existing.resources.levels < candidate.resources.levels + base->level) {
        return std::nullopt;
    }
    if (existing.type == ImageType::e3D) {
        const u32 mip_depth = AdjustMipSize(existing.size.depth, base->level);
        if (mip_depth < candidate.size.depth + base->layer) {
            return std::nullopt;
        }
    } else if (existing.resources.layers < candidate.resources.layers + base->layer) {
        return std::nullopt;
    }
    const bool strict_size = False(options & RelaxedOptions::Size);
    if (!IsBlockLinearSizeCompatible(existing, candidate, base->level, 0, strict_size)) {
        return std::nullopt;
    }
    // TODO: compare block sizes
    return base;
}

bool IsSubresource(const ImageInfo& candidate, const ImageBase& image, GPUVAddr candidate_addr,
                   RelaxedOptions options, bool broken_views, bool native_bgr) {
    return FindSubresource(candidate, image, candidate_addr, options, broken_views, native_bgr)
        .has_value();
}

bool IsSubCopy(const ImageInfo& candidate, const ImageBase& image, GPUVAddr candidate_addr) {
    const std::optional<SubresourceBase> base = image.TryFindBase(candidate_addr);
    if (!base) {
        return false;
    }
    const ImageInfo& existing = image.info;
    if (existing.resources.levels < candidate.resources.levels + base->level) {
        return false;
    }
    if (existing.type == ImageType::e3D) {
        const u32 mip_depth = AdjustMipSize(existing.size.depth, base->level);
        if (mip_depth < candidate.size.depth + base->layer) {
            return false;
        }
    } else {
        if (existing.resources.layers < candidate.resources.layers + base->layer) {
            return false;
        }
    }
    if (!IsBlockLinearSizeCompatibleBPPRelaxed(existing, candidate, base->level, 0)) {
        return false;
    }
    return true;
}

void DeduceBlitImages(ImageInfo& dst_info, ImageInfo& src_info, const ImageBase* dst,
                      const ImageBase* src) {
    const auto original_dst_format = dst_info.format;
    if (src && GetFormatType(src->info.format) != SurfaceType::ColorTexture) {
        src_info.format = src->info.format;
    }
    if (dst && GetFormatType(dst->info.format) != SurfaceType::ColorTexture) {
        dst_info.format = dst->info.format;
    }
    if (src && GetFormatType(src->info.format) != SurfaceType::ColorTexture) {
        dst_info.format = src->info.format;
    }
    if (dst && GetFormatType(dst->info.format) != SurfaceType::ColorTexture) {
        if (src) {
            if (GetFormatType(src->info.format) == SurfaceType::ColorTexture) {
                dst_info.format = original_dst_format;
            }
        } else {
            src_info.format = dst->info.format;
        }
    }
}

u64 MapSizeBytes(const ImageBase& image) {
    if (True(image.flags & ImageFlagBits::AcceleratedUpload) && image.host_level_offset != 0) {
        // Each layer's mip chain from host_level_offset on (see UploadImageContents).
        const auto uploads = FullUploadSwizzles(image.info);
        const u32 tail = image.info.layer_stride -
                         static_cast<u32>(uploads[image.host_level_offset].buffer_offset);
        return u64{tail} * static_cast<u32>(image.info.resources.layers);
    }
    if (True(image.flags & ImageFlagBits::AcceleratedUpload)) {
        return image.guest_size_bytes;
    } else if (True(image.flags & ImageFlagBits::Converted)) {
        return image.converted_size_bytes;
    } else {
        return image.unswizzled_size_bytes;
    }
}

static_assert(CalculateLevelSize(LevelInfo{{1920, 1080, 1}, {0, 2, 0}, {1, 1}, 2, 0, 1}, 0) ==
              0x7f8000);
static_assert(CalculateLevelSize(LevelInfo{{32, 32, 1}, {0, 0, 4}, {1, 1}, 4, 0, 1}, 0) == 0x40000);

static_assert(CalculateLevelSize(LevelInfo{{128, 8, 1}, {0, 4, 0}, {1, 1}, 4, 0, 1}, 0) == 0x40000);

static_assert(CalculateLevelOffset(PixelFormat::R8_SINT, {1920, 1080, 1}, {0, 2, 0}, 0, 7) ==
              0x2afc00);
static_assert(CalculateLevelOffset(PixelFormat::ASTC_2D_12X12_UNORM, {8192, 4096, 1}, {0, 2, 0}, 0,
                                   12) == 0x50d200);

static_assert(CalculateLevelOffset(PixelFormat::A8B8G8R8_UNORM, {1024, 1024, 1}, {0, 4, 0}, 0, 0) ==
              0);
static_assert(CalculateLevelOffset(PixelFormat::A8B8G8R8_UNORM, {1024, 1024, 1}, {0, 4, 0}, 0, 1) ==
              0x400000);
static_assert(CalculateLevelOffset(PixelFormat::A8B8G8R8_UNORM, {1024, 1024, 1}, {0, 4, 0}, 0, 2) ==
              0x500000);
static_assert(CalculateLevelOffset(PixelFormat::A8B8G8R8_UNORM, {1024, 1024, 1}, {0, 4, 0}, 0, 3) ==
              0x540000);
static_assert(CalculateLevelOffset(PixelFormat::A8B8G8R8_UNORM, {1024, 1024, 1}, {0, 4, 0}, 0, 4) ==
              0x550000);
static_assert(CalculateLevelOffset(PixelFormat::A8B8G8R8_UNORM, {1024, 1024, 1}, {0, 4, 0}, 0, 5) ==
              0x554000);
static_assert(CalculateLevelOffset(PixelFormat::A8B8G8R8_UNORM, {1024, 1024, 1}, {0, 4, 0}, 0, 6) ==
              0x555000);
static_assert(CalculateLevelOffset(PixelFormat::A8B8G8R8_UNORM, {1024, 1024, 1}, {0, 4, 0}, 0, 7) ==
              0x555400);
static_assert(CalculateLevelOffset(PixelFormat::A8B8G8R8_UNORM, {1024, 1024, 1}, {0, 4, 0}, 0, 8) ==
              0x555600);
static_assert(CalculateLevelOffset(PixelFormat::A8B8G8R8_UNORM, {1024, 1024, 1}, {0, 4, 0}, 0, 9) ==
              0x555800);

constexpr u32 ValidateLayerSize(PixelFormat format, u32 width, u32 height, u32 block_height,
                                u32 tile_width_spacing, u32 level) {
    const Extent3D size{width, height, 1};
    const Extent3D block{0, block_height, 0};
    const u32 offset = CalculateLevelOffset(format, size, block, tile_width_spacing, level);
    return AlignLayerSize(offset, size, block, DefaultBlockHeight(format), tile_width_spacing);
}

static_assert(ValidateLayerSize(PixelFormat::ASTC_2D_12X12_UNORM, 8192, 4096, 2, 0, 12) ==
              0x50d800);
static_assert(ValidateLayerSize(PixelFormat::A8B8G8R8_UNORM, 1024, 1024, 2, 0, 10) == 0x556000);
static_assert(ValidateLayerSize(PixelFormat::BC3_UNORM, 128, 128, 2, 0, 8) == 0x6000);

static_assert(ValidateLayerSize(PixelFormat::A8B8G8R8_UNORM, 518, 572, 4, 3, 1) == 0x190000,
              "Tile width spacing is not working");
static_assert(ValidateLayerSize(PixelFormat::BC5_UNORM, 1024, 1024, 3, 4, 11) == 0x160000,
              "Compressed tile width spacing is not working");

} // namespace VideoCommon
