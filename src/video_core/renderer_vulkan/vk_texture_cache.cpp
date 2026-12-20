// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <chrono>
#include <limits>
#include <array>
#include <cstdlib>
#include <optional>
#include <span>
#include <string>
#include <memory>
#include <utility>
#include <vector>
#include <boost/container/small_vector.hpp>
#include <bit>
#include <numeric>
#include "common/alignment.h"
#include "common/bit_util.h"
#include "common/div_ceil.h"
#include "common/literals.h"
#include "common/nx2_host_fault.h"
#include "common/nx2_mem_census.h"
#include "common/nx2_mem_profile.h"
#include "common/settings.h"

#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/gpu_split.h"
#include "video_core/nx2.h"
#include "video_core/nx2_bind_diag.h"
#include "video_core/nx2_coh_census.h"
#include "video_core/nx2_coh_dir.h"
#include "video_core/gpu_logging/gpu_logging.h"

#include "video_core/engines/fermi_2d.h"
#include "video_core/renderer_vulkan/blit_image.h"
#include "video_core/renderer_vulkan/maxwell_to_vk.h"
#include "video_core/renderer_vulkan/vk_compute_pass.h"
#include "video_core/renderer_vulkan/vk_render_pass_cache.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/surface.h"
#include "video_core/texture_cache/formatter.h"
#include "video_core/texture_cache/samples_helper.h"
#include "video_core/texture_cache/util.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#include "video_core/textures/decoders.h"
#ifdef NX2_COH_DIAG
#include "common/scope_exit.h"
#include "video_core/nx2_l5_diag.h"
#endif

namespace Vulkan {

using Tegra::Engines::Fermi2D;
using Tegra::Texture::SwizzleSource;
using Tegra::Texture::TextureMipmapFilter;
using VideoCommon::BufferImageCopy;
using VideoCommon::ImageFlagBits;
using VideoCommon::ImageInfo;
using VideoCommon::ImageType;
using VideoCommon::SubresourceRange;
using VideoCore::Surface::BytesPerBlock;
using VideoCore::Surface::HasAlpha;
using VideoCore::Surface::IsPixelFormatASTC;
using VideoCore::Surface::IsPixelFormatInteger;
using VideoCore::Surface::IsPixelFormatSRGB;
using VideoCore::Surface::SurfaceType;

namespace {
constexpr bool ENABLE_MSAA_TILER_RESOLVE = true;
constexpr bool ENABLE_MSAA_RESOLVE_CONSUME = true;
constexpr bool ENABLE_MSAA_COLOR_DISCARD = true;
constexpr bool ENABLE_MSAA_DEPTH_STENCIL_DISCARD = true;

[[nodiscard]] constexpr bool NeedsExplicitBorderColorFormat(VkFormat format) {
    switch (format) {
    case VK_FORMAT_B4G4R4A4_UNORM_PACK16:
    case VK_FORMAT_B5G6R5_UNORM_PACK16:
    case VK_FORMAT_B5G5R5A1_UNORM_PACK16:
        return true;
    default:
        return false;
    }
}

constexpr VkBorderColor ConvertBorderColor(const std::array<float, 4>& color) {
    if (color == std::array<float, 4>{0, 0, 0, 0}) {
        return VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    } else if (color == std::array<float, 4>{0, 0, 0, 1}) {
        return VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
    } else if (color == std::array<float, 4>{1, 1, 1, 1}) {
        return VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    }
    if (color[0] + color[1] + color[2] > 1.35f) {
        // If color elements are brighter than roughly 0.5 average, use white border
        return VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    } else if (color[3] > 0.5f) {
        return VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
    } else {
        return VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    }
}

[[nodiscard]] VkImageType ConvertImageType(const ImageType type) {
    switch (type) {
    case ImageType::e1D:
        return VK_IMAGE_TYPE_1D;
    case ImageType::e2D:
    case ImageType::Linear:
        return VK_IMAGE_TYPE_2D;
    case ImageType::e3D:
        return VK_IMAGE_TYPE_3D;
    case ImageType::Buffer:
        break;
    }
    ASSERT_MSG(false, "Invalid image type={}", type);
    return {};
}

[[nodiscard]] VkSampleCountFlagBits ConvertSampleCount(u32 num_samples) {
    switch (num_samples) {
    case 1:
        return VK_SAMPLE_COUNT_1_BIT;
    case 2:
        return VK_SAMPLE_COUNT_2_BIT;
    case 4:
        return VK_SAMPLE_COUNT_4_BIT;
    case 8:
        return VK_SAMPLE_COUNT_8_BIT;
    case 16:
        return VK_SAMPLE_COUNT_16_BIT;
    default:
        ASSERT_MSG(false, "Invalid number of samples={}", num_samples);
        return VK_SAMPLE_COUNT_1_BIT;
    }
}

[[nodiscard]] VkImageUsageFlags ImageUsageFlags(const MaxwellToVK::FormatInfo& info,
                                                PixelFormat format, bool allow_storage = true) {
    VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                              VK_IMAGE_USAGE_SAMPLED_BIT;
    if (info.attachable) {
        switch (VideoCore::Surface::GetFormatType(format)) {
        case VideoCore::Surface::SurfaceType::ColorTexture:
            usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
            break;
        case VideoCore::Surface::SurfaceType::Depth:
        case VideoCore::Surface::SurfaceType::Stencil:
        case VideoCore::Surface::SurfaceType::DepthStencil:
            usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
            break;
        default:
            ASSERT_MSG(false, "Invalid surface type");
            break;
        }
    }
    if (info.storage && allow_storage) {
        usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    }
    return usage;
}

// An ASTC 2D array whose RGBA8 decode exceeds 1 GiB (title 1's 8192x8192x68 terrain textures).
// These stay on the GPU decoder as RGBA8 with trimmed levels (TrimmedHostInfo) even when other
// ASTC images are re-compressed to BC1/BC3 on the CPU: re-compressing them would not fit either.
[[nodiscard]] bool IsHugeAstcArray(const Device& device, const ImageInfo& info) {
    if (!IsPixelFormatASTC(info.format) || device.IsOptimalAstcSupported() ||
        info.type != ImageType::e2D || info.size.depth != 1) {
        return false;
    }
    u64 bytes = 0;
    for (s32 level = 0; level < info.resources.levels; ++level) {
        bytes += u64{(std::max)(info.size.width >> level, 1U)} *
                 (std::max)(info.size.height >> level, 1U) * 4;
    }
    return bytes * info.resources.layers > (u64{1} << 30);
}

// A large image over Switch 2 sparse blocks nobody has written (title 1's terrain layer pools, 2.9
// GB of R8/RG16/R16 that stay empty in the attract demo) is all zeros: it gets no device memory
// until a write makes the texture cache replace it.
[[nodiscard]] bool IsUnwrittenSparse(const ImageInfo& info, GPUVAddr gpu_addr) {
    const u64 size = VideoCommon::CalculateGuestSizeInBytes(info);
    return size >= Tegra::Nx2UnwrittenSparseMinSize && info.type != ImageType::e1D &&
           info.type != ImageType::Buffer && info.type != ImageType::Linear &&
           Tegra::Nx2SparseUnwritten(gpu_addr, size);
}

// A large color array in a Switch 2 sparse region (title 1's terrain arrays: 13-26% of their
// blocks written) gets memory by layer, as its layers are written: unbacked at first, then
// Image::BindLayers. Only formats uploaded layer by layer: huge ASTC arrays (GPU decode) and
// formats the host samples as they are (native ASTC and BCn too: KosmicKrisp's 8192x8192x68
// ASTC arrays would otherwise be too big to back and stay unbacked).
// A single-layer texture in a sparse region is treated the same way, and gets memory by tile also
// without a mip tail (title 1 keeps nine such textures of 170 and 341 MiB, the pools its tiles
// are mapped into: 2.7 GiB whole, of which it maps 136 MiB).
// So is one in a GPU-only region the game maps its own memory into by tile (Tegra::
// Nx2InGpuOnlyRegion; title 1 has a tenth pool there). Not at an address an image was made at
// for anything but sampling (a render target, a copy's surface): PoolsKeptWhole.

// EDEN_NX2_SPARSE_TILES=0: memory by whole layer, as before memory by tile.
[[nodiscard]] bool SparseTilesAllowed() {
    static const bool allowed = [] {
        const char* const value = std::getenv("EDEN_NX2_SPARSE_TILES");
        return value == nullptr || value[0] != '0';
    }();
    return allowed;
}

/// Guest addresses of single-layer textures that stay whole (TextureCacheRuntime::KeepWholePool;
/// few). The texture cache's thread only; emptied when a runtime is made.
std::vector<GPUVAddr>& PoolsKeptWhole() {
    static std::vector<GPUVAddr> addresses;
    return addresses;
}

[[nodiscard]] bool UsesSparseLayers(const Device& device, const ImageInfo& info, GPUVAddr gpu_addr) {
    if (!device.IsSparseResidencyImageSupported(VK_IMAGE_TYPE_2D) || info.type != ImageType::e2D ||
        info.num_samples != 1 ||
        VideoCore::Surface::GetFormatType(info.format) != VideoCore::Surface::SurfaceType::ColorTexture) {
        return false;
    }
    const bool layer_uploads =
        IsHugeAstcArray(device, info) ||
        ((!IsPixelFormatASTC(info.format) || device.IsOptimalAstcSupported()) &&
         (!IsPixelFormatBCn(info.format) || device.IsOptimalBcnSupported()));
    const u64 size = VideoCommon::CalculateGuestSizeInBytes(info);
    if (!layer_uploads || size < (32U << 20)) {
        return false;
    }
    if (info.resources.layers > 1) {
        return Tegra::Nx2InSparseRegion(gpu_addr, size);
    }
    // A single layer: only where it can have memory by tile (by layer it would get all of its
    // memory at once, and made sparse for nothing): tiles are on, and the guest layout is one
    // whose byte ranges ImageRowRects turns into rectangles (Image::InitSparseTiles asks the
    // same; what the driver says of the image is known only once it is made).
    if (!SparseTilesAllowed() ||
        !(Tegra::Nx2InSparseRegion(gpu_addr, size) || Tegra::Nx2InGpuOnlyRegion(gpu_addr, size)) ||
        std::ranges::find(PoolsKeptWhole(), gpu_addr) != PoolsKeptWhole().end()) {
        return false;
    }
    const std::array whole{std::pair<u64, u64>{0, info.layer_stride}};
    return !VideoCommon::ImageRowRects(info, whole).empty();
}

// EDEN_NX2_SPARSE_IMAGES=0|layers|layers:<pixel format>|unwritten: which images are made sparse
// (default both, where the driver has sparse residency); for isolating rendering differences.
[[nodiscard]] bool SparseImagesAllowed(bool layers, PixelFormat format) {
    static const std::string value = [] {
        const char* env = std::getenv("EDEN_NX2_SPARSE_IMAGES");
        return std::string{env != nullptr ? env : ""};
    }();
    if (value.empty()) {
        return true;
    }
    if (!layers) {
        return value == "unwritten";
    }
    if (value.starts_with("layers:")) {
        return std::to_string(static_cast<u32>(format)) == value.substr(7);
    }
    return value == "layers";
}

// Memory profile, sparse array trim (Common::MemProfile, sparse_array_trim; Low memory): the
// top guest mip levels the host image of a SparseLayers array does not keep, for the compressed
// formats the host samples as they are (title 1's three 8192x8192x68 terrain arrays: 8.7 GiB
// with every layer bound, a sixteenth of that from guest mip 2 on), down to 2048 texels on the
// longer side at most. Such an image serves sampling only and stands alone: the texture cache
// has it made whole where another image is made over it, or beside aliases, overlaps or GPU data
// to copy in (KeepUntrimmed).
[[nodiscard]] u32 SparseArrayTrim(const TextureCacheRuntime& runtime, const ImageInfo& info,
                                  GPUVAddr gpu_addr) {
    const u32 trim = Common::MemProfile::Get().sparse_array_trim;
    // (Arrays only: a single-layer texture there is a pool the game addresses by tile, whose
    // top level is the data itself. Joined bitwise: this is profiled too.)
    if (trim == 0 || static_cast<bool>((info.resources.levels <= 1) | (info.resources.layers <= 1)) ||
        !(IsPixelFormatASTC(info.format) || IsPixelFormatBCn(info.format)) ||
        IsHugeAstcArray(runtime.device, info) ||
        !UsesSparseLayers(runtime.device, info, gpu_addr) ||
        !SparseImagesAllowed(true, info.format) || runtime.IsKeptUntrimmed(gpu_addr)) {
        return 0;
    }
    // Never below 2048 texels on the longer side, and at least one level stays.
    constexpr u32 MinSide = 2048;
    const u32 side = (std::max)(info.size.width, info.size.height);
    u32 depth = (std::min)(trim, static_cast<u32>(info.resources.levels) - 1);
    while (depth != 0 && (side >> depth) < MinSide) {
        --depth;
    }
    return depth;
}

// The most device memory one SparseLayers image binds: 768 MiB, 384 MiB on GPUs with less than
// 7 GiB (title 1's BC6H arrays are 85 MB a layer). No cap on Apple's unified memory (KosmicKrisp):
// a layer over it would read zero although it was written, and a dense image there takes the
// whole size anyway.
[[nodiscard]] VkDeviceSize SparseLayersCap(const Device& device) {
    if (device.IsKosmicKrisp()) {
        return (std::numeric_limits<VkDeviceSize>::max)();
    }
    return device.GetDeviceLocalMemory() < (u64{7} << 30) ? (VkDeviceSize{384} << 20)
                                                           : (VkDeviceSize{768} << 20);
}

// The host format of a huge ASTC array: the GPU decoder's RGBA8 (sRGB kept for sampling).
[[nodiscard]] std::optional<VkFormat> HugeAstcHostFormat(const Device& device, const ImageInfo& info) {
    if (!IsHugeAstcArray(device, info)) {
        return std::nullopt;
    }
    return VideoCore::Surface::IsPixelFormatSRGB(info.format) ? VK_FORMAT_A8B8G8R8_SRGB_PACK32
                                                              : VK_FORMAT_A8B8G8R8_UNORM_PACK32;
}

constexpr std::array<VkFormat, 2> HugeAstcViewFormats{VK_FORMAT_A8B8G8R8_UNORM_PACK32,
                                                       VK_FORMAT_A8B8G8R8_SRGB_PACK32};

// Opaque ASTC (ImageInfo::astc_opaque) re-compressed to BC1 instead of BC3.
[[nodiscard]] bool IsOpaqueBc1Astc(const Device& device, const ImageInfo& info) {
    return info.astc_opaque && IsPixelFormatASTC(info.format) && !IsHugeAstcArray(device, info);
}

constexpr std::array<VkFormat, 2> OpaqueAstcViewFormats{VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
                                                         VK_FORMAT_BC1_RGBA_SRGB_BLOCK};

[[nodiscard]] std::optional<VkFormat> AstcHostFormat(const Device& device, const ImageInfo& info) {
    if (IsOpaqueBc1Astc(device, info)) {
        return VideoCore::Surface::IsPixelFormatSRGB(info.format) ? VK_FORMAT_BC1_RGBA_SRGB_BLOCK
                                                                  : VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
    }
    return HugeAstcHostFormat(device, info);
}

// ASTC that the GPU decodes and re-compresses to BC1/BC3 itself (TranscodeAstcToBcn): no CPU
// decode, so streamed textures are ready the frame they are first used instead of seconds later.
[[nodiscard]] bool WillUseGpuBcnTranscode(const Device& device, const ImageInfo& info) {
    if (!IsPixelFormatASTC(info.format) || device.IsOptimalAstcSupported() ||
        IsHugeAstcArray(device, info) || info.type != ImageType::e2D || info.size.depth != 1) {
        return false;
    }
    return Settings::values.accelerate_astc.GetValue() == Settings::AstcDecodeMode::Gpu &&
           Settings::GetAstcRecompression() != Settings::AstcRecompression::Uncompressed;
}

[[nodiscard]] bool WillUseAcceleratedAstcDecode(const Device& device, const ImageInfo& info) {
    if (!IsPixelFormatASTC(info.format) || device.IsOptimalAstcSupported()) {
        return false;
    }
    if (IsHugeAstcArray(device, info)) {
        return true;
    }
    if (Settings::values.accelerate_astc.GetValue() != Settings::AstcDecodeMode::Gpu) {
        return false;
    }
    return Settings::GetAstcRecompression() == Settings::AstcRecompression::Uncompressed &&
           info.size.depth == 1;
}

// The most a trimmed ASTC array keeps on the host: 512 MiB, 256 MiB on GPUs with less than 7 GiB
// (title 1's two terrain arrays took 724 MiB of a 6 GB card next to ~1.2 GB of other sparse terrain
// textures). EDEN_NX2_ASTC_ARRAY_MIB=<MiB> sets it.
[[nodiscard]] u64 TrimmedAstcArrayLimit(const Device& device) {
    static const u64 forced = [] {
        const char* value = std::getenv("EDEN_NX2_ASTC_ARRAY_MIB");
        return value != nullptr ? std::strtoull(value, nullptr, 10) << 20 : 0ULL;
    }();
    if (forced != 0) {
        return forced;
    }
    return device.GetDeviceLocalMemory() < (u64{7} << 30) ? (u64{256} << 20) : (u64{512} << 20);
}

// The host shape of an image whose decoded copy would not fit in VRAM: a GPU-decoded ASTC array
// over 1 GiB as RGBA8 (title 1's 8192x8192x68 ASTC 8x8 virtual textures are 24 GB each) keeps only
// its mip levels from `level_offset` on, so host mip 0 is guest mip `level_offset`. Normalized
// coordinates and derivative LOD still address it correctly; explicit LODs sample one level lower.
[[nodiscard]] ImageInfo TrimmedHostInfo(const Device& device, const ImageInfo& info, u32& level_offset) {
    level_offset = 0;
    const bool decoded = WillUseAcceleratedAstcDecode(device, info);
    if (info.type != ImageType::e2D || !(decoded || WillUseGpuBcnTranscode(device, info))) {
        return info;
    }
    const u32 levels = static_cast<u32>(info.resources.levels);
    const auto host_info = [&] {
        ImageInfo host = info;
        host.size.width = (std::max)(info.size.width >> level_offset, 1U);
        host.size.height = (std::max)(info.size.height >> level_offset, 1U);
        host.resources.levels -= static_cast<s32>(level_offset);
        return host;
    };
    // Switch 2 ASTC textures decoded on the GPU keep at most 2048 texels a side: a 4K texture is
    // held from its next mip level on (a quarter of the video memory and decode work). The game's
    // own mips are used, so nothing is resampled. EDEN_NS2_FULL_TEXTURES=1 keeps them whole.
    constexpr u32 MaxNativeSize = 2048;
    static const bool full_textures = std::getenv("EDEN_NS2_FULL_TEXTURES") != nullptr;
    if (info.native_tiling && !full_textures) {
        while (level_offset + 1 < levels &&
               (std::max)(info.size.width >> level_offset, info.size.height >> level_offset) >
                   MaxNativeSize) {
            ++level_offset;
        }
    }
    if (!decoded) {
        return level_offset != 0 ? host_info() : info;
    }
    const auto decoded_bytes = [&](u32 skip) {
        u64 bytes = 0;
        for (s32 level = static_cast<s32>(skip); level < info.resources.levels; ++level) {
            bytes += u64{(std::max)(info.size.width >> level, 1U)} *
                     (std::max)(info.size.height >> level, 1U) * 4;
        }
        return bytes * info.resources.layers;
    };
    if (decoded_bytes(level_offset) <= (u64{1} << 30)) {
        return level_offset != 0 ? host_info() : info;
    }
    const u64 limit = TrimmedAstcArrayLimit(device);
    while (level_offset + 1 < levels && decoded_bytes(level_offset) > limit) {
        ++level_offset;
    }
    const ImageInfo host = host_info();
    LOG_WARNING(Render_Vulkan, "{}x{}x{} ASTC image would be {} MiB decoded; keeping mip levels {}+ ({}x{})",
                info.size.width, info.size.height, info.resources.layers, decoded_bytes(0) >> 20,
                level_offset, host.size.width, host.size.height);
    return host;
}

// Memory profile, texture trim (Common::MemProfile sampled_trim; Low memory): the same for the
// other large sampled textures (title 1 holds 3.2 GiB of uncompressed textures over 2048 texels a
// side with their mip chains). Colour formats the host samples as they are, outside the sparse
// regions, at native resolution, down to sampled_trim_min_side texels on the longer side at most
// (2048, Low 512). The texture
// cache keeps everything that is not made for sampling whole (KeepUntrimmed) and gives a trimmed
// image to sampling only.
[[nodiscard]] u32 SampledTrim(const TextureCacheRuntime& runtime, const ImageInfo& info,
                              GPUVAddr gpu_addr) {
    const u32 trim = Common::MemProfile::Get().sampled_trim;
    if (trim == 0 || info.type != ImageType::e2D || info.size.depth != 1 ||
        info.num_samples != 1 || info.resources.levels <= 1 ||
        VideoCore::Surface::GetFormatType(info.format) !=
            VideoCore::Surface::SurfaceType::ColorTexture ||
        (IsPixelFormatASTC(info.format) && !runtime.device.IsOptimalAstcSupported()) ||
        (IsPixelFormatBCn(info.format) && !runtime.device.IsOptimalBcnSupported()) ||
        Settings::values.resolution_info.active ||
        Tegra::Nx2InSparseRegion(gpu_addr, VideoCommon::CalculateGuestSizeInBytes(info)) ||
        // (Nor a single-layer texture that gets memory by tile in a GPU-only region: a pool.)
        UsesSparseLayers(runtime.device, info, gpu_addr) || runtime.IsKeptUntrimmed(gpu_addr)) {
        return 0;
    }
    const u32 min_side = Common::MemProfile::Get().sampled_trim_min_side;
    const u32 side = (std::max)(info.size.width, info.size.height);
    u32 depth = (std::min)(trim, static_cast<u32>(info.resources.levels) - 1);
    while (depth != 0 && (side >> depth) < min_side) {
        --depth;
    }
    return depth;
}

// The memory profile's trim of an image at `gpu_addr`: as a sparse array or as a sampled texture.
[[nodiscard]] u32 ProfileTrim(const TextureCacheRuntime& runtime, const ImageInfo& info,
                              GPUVAddr gpu_addr) {
    const u32 array_trim = SparseArrayTrim(runtime, info, gpu_addr);
    return array_trim != 0 ? array_trim : SampledTrim(runtime, info, gpu_addr);
}

// TrimmedHostInfo's result with the memory profile's trim applied: `host` and `level_offset` as
// they are unless ProfileTrim trims this image. Out of line and noexcept: the image
// constructor's control flow is profiled.
[[nodiscard, gnu::noinline]] ImageInfo ArrayTrimmed(const TextureCacheRuntime& runtime,
                                                    GPUVAddr gpu_addr, const ImageInfo& info,
                                                    const ImageInfo& host,
                                                    u32& level_offset) noexcept {
    const u32 trim = ProfileTrim(runtime, info, gpu_addr);
    if (trim == 0) {
        return host;
    }
    level_offset = trim;
    ImageInfo trimmed = info;
    trimmed.size.width = (std::max)(info.size.width >> trim, 1U);
    trimmed.size.height = (std::max)(info.size.height >> trim, 1U);
    trimmed.resources.levels -= static_cast<s32>(trim);
    return trimmed;
}

[[nodiscard]] VkImageCreateInfo MakeImageCreateInfo(const Device& device, const ImageInfo& info,
                                                    std::optional<VkFormat> format_override = {}) {
    auto format_info =
        MaxwellToVK::SurfaceFormat(device, FormatType::Optimal, false, info.format);
    if (format_override) {
        format_info.format = *format_override;
        format_info.attachable = false;
        format_info.storage = true;
    }
    VkImageCreateFlags flags{};
    if (info.type == ImageType::e2D && info.resources.layers >= 6 &&
        info.size.width == info.size.height && !device.HasBrokenCubeImageCompatibility()) {
        flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    }
    if (info.type == ImageType::e3D) {
        flags |= VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT;
    }
    const auto [samples_x, samples_y] = VideoCommon::SamplesLog2(info.num_samples);
    const bool allow_storage =
        info.num_samples == 1 || device.IsStorageImageMultisampleSupported();
    return VkImageCreateInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = nullptr,
        .flags = flags,
        .imageType = ConvertImageType(info.type),
        .format = format_info.format,
        .extent{
            .width = info.size.width >> samples_x,
            .height = info.size.height >> samples_y,
            .depth = info.size.depth,
        },
        .mipLevels = static_cast<u32>(info.resources.levels),
        .arrayLayers = static_cast<u32>(info.resources.layers),
        .samples = ConvertSampleCount(info.num_samples),
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = ImageUsageFlags(format_info, info.format, allow_storage),
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
}

[[nodiscard]] VkImageCreateInfo MakeMsaaScratchImageCreateInfo(const Device& device,
                                                               const ImageInfo& info,
                                                               VkImageUsageFlags usage) {
    ImageInfo temp_info = info;
    temp_info.num_samples = 1;
    VkImageCreateInfo image_ci = MakeImageCreateInfo(device, temp_info);
    image_ci.format =
        MaxwellToVK::SurfaceFormat(device, FormatType::Optimal, true, info.format).format;
    image_ci.usage = usage;
    return image_ci;
}

// EDEN_NX2_IMAGE_DEDICATED_MIB=<n> (1..4096; unset, 0 or anything else: off): an image of n MiB
// or more (its guest size) gets device memory of its own instead of a place in a shared block,
// so that the memory goes back to the driver when the image is deleted. For the A/B against the
// unused space large textures leave in the blocks. (Out of line: MakeImage is profiled.)
[[gnu::noinline]] bool WantsOwnMemory(const ImageInfo& info) {
    static const u64 dedicated_min = [] {
        const char* const value = std::getenv("EDEN_NX2_IMAGE_DEDICATED_MIB");
        const u64 mib = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        const u64 bytes = mib >= 1 && mib <= 4096 ? mib << 20 : 0;
        if (value != nullptr) {
            LOG_INFO(Render_Vulkan, "Images of {} MiB and more get memory of their own "
                                    "(EDEN_NX2_IMAGE_DEDICATED_MIB={}; 0: none do)",
                     bytes >> 20, value);
        }
        return bytes;
    }();
    return dedicated_min != 0 && VideoCommon::CalculateGuestSizeInBytes(info) >= dedicated_min;
}

[[nodiscard]] vk::Image MakeImage(const Device& device, const MemoryAllocator& allocator,
                                  const ImageInfo& info, std::span<const VkFormat> view_formats,
                                  std::optional<VkFormat> format_override = {},
                                  bool unbacked = false) {
    if (info.type == ImageType::Buffer) {
        return vk::Image{};
    }
    VkImageCreateInfo image_ci = MakeImageCreateInfo(device, info, format_override);
    const VkImageFormatListCreateInfo image_format_list = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
        .pNext = nullptr,
        .viewFormatCount = static_cast<u32>(view_formats.size()),
        .pViewFormats = view_formats.data(),
    };
    if (view_formats.size() > 1) {
        image_ci.flags |=
            VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;

        const bool has_storage_compatible_view =
            std::any_of(view_formats.begin(), view_formats.end(), [&device](VkFormat view_format) {
                return device.IsFormatSupported(view_format, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT,
                                                FormatType::Optimal);
            });
        if (has_storage_compatible_view) {
            image_ci.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
        }

        if (device.IsKhrImageFormatListSupported()) {
            image_ci.pNext = &image_format_list;
        }
    }
    if (unbacked) {
        if (vk::Image image = allocator.CreateUnbackedImage(image_ci)) {
            return image;
        }
    }
    return allocator.CreateImage(image_ci, WantsOwnMemory(info));
}

[[nodiscard]] vk::ImageView MakeStorageView(const vk::Device& device, u32 level, VkImage image,
                                            VkFormat format, u32 base_layer = 0,
                                            u32 layer_count = VK_REMAINING_ARRAY_LAYERS) {
    static constexpr VkImageViewUsageCreateInfo storage_image_view_usage_create_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
        .pNext = nullptr,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT,
    };
    return device.CreateImageView(VkImageViewCreateInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .pNext = &storage_image_view_usage_create_info,
        .flags = 0,
        .image = image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
        .format = format,
        .components{
            .r = VK_COMPONENT_SWIZZLE_IDENTITY,
            .g = VK_COMPONENT_SWIZZLE_IDENTITY,
            .b = VK_COMPONENT_SWIZZLE_IDENTITY,
            .a = VK_COMPONENT_SWIZZLE_IDENTITY,
        },
        .subresourceRange{
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = level,
            .levelCount = 1,
            .baseArrayLayer = base_layer,
            .layerCount = layer_count,
        },
    });
}

[[nodiscard]] VkImageAspectFlags ImageAspectMask(PixelFormat format) {
    switch (VideoCore::Surface::GetFormatType(format)) {
    case VideoCore::Surface::SurfaceType::ColorTexture:
        return VK_IMAGE_ASPECT_COLOR_BIT;
    case VideoCore::Surface::SurfaceType::Depth:
        return VK_IMAGE_ASPECT_DEPTH_BIT;
    case VideoCore::Surface::SurfaceType::Stencil:
        return VK_IMAGE_ASPECT_STENCIL_BIT;
    case VideoCore::Surface::SurfaceType::DepthStencil:
        return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    default:
        ASSERT_MSG(false, "Invalid surface type");
        return VkImageAspectFlags{};
    }
}

[[nodiscard]] bool IsLdrAstcFormat(VkFormat format) {
    return format >= VK_FORMAT_ASTC_4x4_UNORM_BLOCK && format <= VK_FORMAT_ASTC_12x12_SRGB_BLOCK;
}

[[nodiscard]] VkImageAspectFlags ImageViewAspectMask(const VideoCommon::ImageViewInfo& info) {
    if (info.IsRenderTarget()) {
        return ImageAspectMask(info.format);
    }
    bool any_r =
        std::ranges::any_of(info.Swizzle(), [](SwizzleSource s) { return s == SwizzleSource::R; });
    switch (info.format) {
    case PixelFormat::D24_UNORM_S8_UINT:
    case PixelFormat::D32_FLOAT_S8_UINT:
        // R = depth, G = stencil
        return any_r ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_STENCIL_BIT;
    case PixelFormat::S8_UINT_D24_UNORM:
        // R = stencil, G = depth
        return any_r ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT;
    case PixelFormat::D16_UNORM:
    case PixelFormat::D32_FLOAT:
    case PixelFormat::X8_D24_UNORM:
        return VK_IMAGE_ASPECT_DEPTH_BIT;
    case PixelFormat::S8_UINT:
        return VK_IMAGE_ASPECT_STENCIL_BIT;
    default:
        return VK_IMAGE_ASPECT_COLOR_BIT;
    }
}

[[nodiscard]] VkComponentSwizzle ComponentSwizzle(SwizzleSource swizzle) {
    switch (swizzle) {
    case SwizzleSource::Zero:
        return VK_COMPONENT_SWIZZLE_ZERO;
    case SwizzleSource::R:
        return VK_COMPONENT_SWIZZLE_R;
    case SwizzleSource::G:
        return VK_COMPONENT_SWIZZLE_G;
    case SwizzleSource::B:
        return VK_COMPONENT_SWIZZLE_B;
    case SwizzleSource::A:
        return VK_COMPONENT_SWIZZLE_A;
    case SwizzleSource::OneFloat:
    case SwizzleSource::OneInt:
        return VK_COMPONENT_SWIZZLE_ONE;
    }
    ASSERT_MSG(false, "Invalid swizzle={}", swizzle);
    return VK_COMPONENT_SWIZZLE_ZERO;
}

void SanitizeDepthStencilSwizzle(std::array<SwizzleSource, 4>& swizzle,
                                 bool supports_depth_stencil_swizzle_one) {
    if (supports_depth_stencil_swizzle_one) {
        return;
    }
    std::replace_if(swizzle.begin(), swizzle.end(),
                    [](SwizzleSource value) {
                        return value == SwizzleSource::OneFloat ||
                               value == SwizzleSource::OneInt;
                    },
                    SwizzleSource::Zero);
}

[[nodiscard]] VkImageViewType ImageViewType(Shader::TextureType type) {
    switch (type) {
    case Shader::TextureType::Color1D:
        return VK_IMAGE_VIEW_TYPE_1D;
    case Shader::TextureType::Color2D:
    case Shader::TextureType::Color2DRect:
        return VK_IMAGE_VIEW_TYPE_2D;
    case Shader::TextureType::ColorCube:
        return VK_IMAGE_VIEW_TYPE_CUBE;
    case Shader::TextureType::Color3D:
        return VK_IMAGE_VIEW_TYPE_3D;
    case Shader::TextureType::ColorArray1D:
        return VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    case Shader::TextureType::ColorArray2D:
        return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    case Shader::TextureType::ColorArrayCube:
        return VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    case Shader::TextureType::Buffer:
        ASSERT_MSG(false, "Texture buffers can't be image views");
        return VK_IMAGE_VIEW_TYPE_1D;
    }
    ASSERT_MSG(false, "Invalid image view type={}", type);
    return VK_IMAGE_VIEW_TYPE_2D;
}

[[nodiscard]] VkImageViewType ImageViewType(VideoCommon::ImageViewType type) {
    switch (type) {
    case VideoCommon::ImageViewType::e1D:
        return VK_IMAGE_VIEW_TYPE_1D;
    case VideoCommon::ImageViewType::e2D:
    case VideoCommon::ImageViewType::Rect:
        return VK_IMAGE_VIEW_TYPE_2D;
    case VideoCommon::ImageViewType::Cube:
        return VK_IMAGE_VIEW_TYPE_CUBE;
    case VideoCommon::ImageViewType::e3D:
        return VK_IMAGE_VIEW_TYPE_3D;
    case VideoCommon::ImageViewType::e1DArray:
        return VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    case VideoCommon::ImageViewType::e2DArray:
        return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    case VideoCommon::ImageViewType::CubeArray:
        return VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    case VideoCommon::ImageViewType::Buffer:
        ASSERT_MSG(false, "Texture buffers can't be image views");
        return VK_IMAGE_VIEW_TYPE_1D;
    }
    ASSERT_MSG(false, "Invalid image view type={}", type);
    return VK_IMAGE_VIEW_TYPE_2D;
}

[[nodiscard]] VkImageSubresourceLayers MakeImageSubresourceLayers(
    VideoCommon::SubresourceLayers subresource, VkImageAspectFlags aspect_mask) {
    return VkImageSubresourceLayers{
        .aspectMask = aspect_mask,
        .mipLevel = static_cast<u32>(subresource.base_level),
        .baseArrayLayer = static_cast<u32>(subresource.base_layer),
        .layerCount = static_cast<u32>(subresource.num_layers),
    };
}

[[nodiscard]] VkOffset3D MakeOffset3D(VideoCommon::Offset3D offset3d) {
    return VkOffset3D{
        .x = offset3d.x,
        .y = offset3d.y,
        .z = offset3d.z,
    };
}

[[nodiscard]] VkExtent3D MakeExtent3D(VideoCommon::Extent3D extent3d) {
    return VkExtent3D{
        .width = static_cast<u32>(extent3d.width),
        .height = static_cast<u32>(extent3d.height),
        .depth = static_cast<u32>(extent3d.depth),
    };
}

[[nodiscard]] VkImageCopy MakeImageCopy(const VideoCommon::ImageCopy& copy,
                                        VkImageAspectFlags aspect_mask) noexcept {
    return VkImageCopy{
        .srcSubresource = MakeImageSubresourceLayers(copy.src_subresource, aspect_mask),
        .srcOffset = MakeOffset3D(copy.src_offset),
        .dstSubresource = MakeImageSubresourceLayers(copy.dst_subresource, aspect_mask),
        .dstOffset = MakeOffset3D(copy.dst_offset),
        .extent = MakeExtent3D(copy.extent),
    };
}

[[nodiscard]] VkBufferImageCopy MakeBufferImageCopy(const VideoCommon::ImageCopy& copy, bool is_src,
                                                    VkImageAspectFlags aspect_mask) noexcept {
    return VkBufferImageCopy{
        .bufferOffset = 0,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource = MakeImageSubresourceLayers(
            is_src ? copy.src_subresource : copy.dst_subresource, aspect_mask),
        .imageOffset = MakeOffset3D(is_src ? copy.src_offset : copy.dst_offset),
        .imageExtent = MakeExtent3D(copy.extent),
    };
}

[[maybe_unused]] [[nodiscard]] boost::container::small_vector<VkBufferCopy, 16>
TransformBufferCopies(std::span<const VideoCommon::BufferCopy> copies, size_t buffer_offset) {
    boost::container::small_vector<VkBufferCopy, 16> result(copies.size());
    std::ranges::transform(
        copies, result.begin(), [buffer_offset](const VideoCommon::BufferCopy& copy) {
            return VkBufferCopy{
                .srcOffset = static_cast<VkDeviceSize>(copy.src_offset + buffer_offset),
                .dstOffset = static_cast<VkDeviceSize>(copy.dst_offset),
                .size = static_cast<VkDeviceSize>(copy.size),
            };
        });
    return result;
}

[[nodiscard]] boost::container::small_vector<VkBufferImageCopy, 16> TransformBufferImageCopies(
    std::span<const BufferImageCopy> copies, size_t buffer_offset, VkImageAspectFlags aspect_mask) {
    struct Maker {
        VkBufferImageCopy operator()(const BufferImageCopy& copy) const {
            return VkBufferImageCopy{
                .bufferOffset = copy.buffer_offset + buffer_offset,
                .bufferRowLength = copy.buffer_row_length,
                .bufferImageHeight = copy.buffer_image_height,
                .imageSubresource =
                    {
                        .aspectMask = aspect_mask,
                        .mipLevel = static_cast<u32>(copy.image_subresource.base_level),
                        .baseArrayLayer = static_cast<u32>(copy.image_subresource.base_layer),
                        .layerCount = static_cast<u32>(copy.image_subresource.num_layers),
                    },
                .imageOffset =
                    {
                        .x = copy.image_offset.x,
                        .y = copy.image_offset.y,
                        .z = copy.image_offset.z,
                    },
                .imageExtent =
                    {
                        .width = copy.image_extent.width,
                        .height = copy.image_extent.height,
                        .depth = copy.image_extent.depth,
                    },
            };
        }
        size_t buffer_offset;
        VkImageAspectFlags aspect_mask;
    };
    if (aspect_mask == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) {
        boost::container::small_vector<VkBufferImageCopy, 16> result(copies.size() * 2);
        std::ranges::transform(copies, result.begin(),
                               Maker{buffer_offset, VK_IMAGE_ASPECT_DEPTH_BIT});
        std::ranges::transform(copies, result.begin() + copies.size(),
                               Maker{buffer_offset, VK_IMAGE_ASPECT_STENCIL_BIT});
        return result;
    } else {
        boost::container::small_vector<VkBufferImageCopy, 16> result(copies.size());
        std::ranges::transform(copies, result.begin(), Maker{buffer_offset, aspect_mask});
        return result;
    }
}

[[nodiscard]] VkImageSubresourceRange MakeSubresourceRange(VkImageAspectFlags aspect_mask,
                                                           const SubresourceRange& range) {
    return VkImageSubresourceRange{
        .aspectMask = aspect_mask,
        .baseMipLevel = static_cast<u32>(range.base.level),
        .levelCount = static_cast<u32>(range.extent.levels),
        .baseArrayLayer = static_cast<u32>(range.base.layer),
        .layerCount = static_cast<u32>(range.extent.layers),
    };
}

// A guest view's levels on a host image that keeps only levels >= host_level_offset.
[[nodiscard]] SubresourceRange HostRange(const Image& image, SubresourceRange range) {
    const s32 skip = static_cast<s32>(image.host_level_offset);
    if (skip == 0) {
        return range;
    }
    const s32 host_levels = image.info.resources.levels - skip;
    const s32 base = std::clamp(range.base.level - skip, 0, host_levels - 1);
    const s32 end = std::clamp(range.base.level + range.extent.levels - skip, base + 1, host_levels);
    range.base.level = base;
    range.extent.levels = end - base;
    return range;
}

[[nodiscard]] VkImageSubresourceRange MakeSubresourceRange(const ImageView* image_view) {
    SubresourceRange range = image_view->range;
    if (True(image_view->flags & VideoCommon::ImageViewFlagBits::Slice)) {
        // Slice image views always affect a single layer, but their subresource range corresponds
        // to the slice. Override the value to affect a single layer.
        range.base.layer = 0;
        range.extent.layers = 1;
    }
    return MakeSubresourceRange(ImageAspectMask(image_view->format), range);
}

[[nodiscard]] VkImageSubresourceLayers MakeSubresourceLayers(const ImageView* image_view) {
    return VkImageSubresourceLayers{
        .aspectMask = ImageAspectMask(image_view->format),
        .mipLevel = static_cast<u32>(image_view->range.base.level),
        .baseArrayLayer = static_cast<u32>(image_view->range.base.layer),
        .layerCount = static_cast<u32>(image_view->range.extent.layers),
    };
}

[[nodiscard]] SwizzleSource ConvertGreenRed(SwizzleSource value) {
    switch (value) {
    case SwizzleSource::G:
        return SwizzleSource::R;
    default:
        return value;
    }
}

[[nodiscard]] SwizzleSource SwapBlueRed(SwizzleSource value) {
    switch (value) {
    case SwizzleSource::R:
        return SwizzleSource::B;
    case SwizzleSource::B:
        return SwizzleSource::R;
    default:
        return value;
    }
}

[[nodiscard]] SwizzleSource SwapGreenRed(SwizzleSource value) {
    switch (value) {
    case SwizzleSource::R:
        return SwizzleSource::G;
    case SwizzleSource::G:
        return SwizzleSource::R;
    default:
        return value;
    }
}

[[nodiscard]] SwizzleSource SwapSpecial(SwizzleSource value) {
    switch (value) {
    case SwizzleSource::A:
        return SwizzleSource::R;
    case SwizzleSource::R:
        return SwizzleSource::A;
    case SwizzleSource::G:
        return SwizzleSource::B;
    case SwizzleSource::B:
        return SwizzleSource::G;
    default:
        return value;
    }
}
struct RangedBarrierRange {
    u32 min_mip = (std::numeric_limits<u32>::max)();
    u32 max_mip = (std::numeric_limits<u32>::min)();
    u32 min_layer = (std::numeric_limits<u32>::max)();
    u32 max_layer = (std::numeric_limits<u32>::min)();

    void AddLayers(const VkImageSubresourceLayers& layers) {
        min_mip = (std::min)(min_mip, layers.mipLevel);
        max_mip = (std::max)(max_mip, layers.mipLevel + 1);
        min_layer = (std::min)(min_layer, layers.baseArrayLayer);
        max_layer = (std::max)(max_layer, layers.baseArrayLayer + layers.layerCount);
    }

    VkImageSubresourceRange SubresourceRange(VkImageAspectFlags aspect_mask) const noexcept {
        return VkImageSubresourceRange{
            .aspectMask = aspect_mask,
            .baseMipLevel = min_mip,
            .levelCount = max_mip - min_mip,
            .baseArrayLayer = min_layer,
            .layerCount = max_layer - min_layer,
        };
    }
};
void CopyBufferToImage(vk::CommandBuffer cmdbuf, VkBuffer src_buffer, VkImage image,
                       VkImageAspectFlags aspect_mask, bool is_initialized,
                       std::span<const VkBufferImageCopy> copies) {
    static constexpr VkAccessFlags WRITE_ACCESS_FLAGS =
                                           VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                           VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    static constexpr VkAccessFlags READ_ACCESS_FLAGS = VK_ACCESS_SHADER_READ_BIT |
                                                       VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                                       VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT;

    //  Compute exact mip/layer range being written to
    RangedBarrierRange range;
    for (const auto& region : copies) {
        range.AddLayers(region.imageSubresource);
    }
    const VkImageSubresourceRange subresource_range = range.SubresourceRange(aspect_mask);

    const VkImageMemoryBarrier read_barrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = WRITE_ACCESS_FLAGS,
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = is_initialized ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image,
            .subresourceRange = subresource_range,
    };

    const VkImageMemoryBarrier write_barrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = WRITE_ACCESS_FLAGS | READ_ACCESS_FLAGS,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image,
            .subresourceRange = subresource_range,
    };

    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                           VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                           read_barrier);
    cmdbuf.CopyBufferToImage(src_buffer, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, copies);
    // TODO: Move this to another API
    cmdbuf.PipelineBarrier(
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            0, nullptr, nullptr, write_barrier);
}

[[nodiscard]] VkImageBlit MakeImageBlit(const Region2D& dst_region, const Region2D& src_region,
                                        const VkImageSubresourceLayers& dst_layers,
                                        const VkImageSubresourceLayers& src_layers) {
    return VkImageBlit{
        .srcSubresource = src_layers,
        .srcOffsets =
            {
                {
                    .x = src_region.start.x,
                    .y = src_region.start.y,
                    .z = 0,
                },
                {
                    .x = src_region.end.x,
                    .y = src_region.end.y,
                    .z = 1,
                },
            },
        .dstSubresource = dst_layers,
        .dstOffsets =
            {
                {
                    .x = dst_region.start.x,
                    .y = dst_region.start.y,
                    .z = 0,
                },
                {
                    .x = dst_region.end.x,
                    .y = dst_region.end.y,
                    .z = 1,
                },
            },
    };
}

[[nodiscard]] bool HaveSameExtent(const Region2D& dst_region, const Region2D& src_region) {
    return dst_region.end.x - dst_region.start.x == src_region.end.x - src_region.start.x &&
           dst_region.end.y - dst_region.start.y == src_region.end.y - src_region.start.y;
}

[[nodiscard]] VkImageResolve MakeImageResolve(const Region2D& dst_region,
                                              const Region2D& src_region,
                                              const VkImageSubresourceLayers& dst_layers,
                                              const VkImageSubresourceLayers& src_layers) {
    return VkImageResolve{
        .srcSubresource = src_layers,
        .srcOffset =
            {
                .x = src_region.start.x,
                .y = src_region.start.y,
                .z = 0,
            },
        .dstSubresource = dst_layers,
        .dstOffset =
            {
                .x = dst_region.start.x,
                .y = dst_region.start.y,
                .z = 0,
            },
        .extent =
            {
                .width = static_cast<u32>(dst_region.end.x - dst_region.start.x),
                .height = static_cast<u32>(dst_region.end.y - dst_region.start.y),
                .depth = 1,
            },
    };
}

void TryTransformSwizzleIfNeeded(PixelFormat format, std::array<SwizzleSource, 4>& swizzle,
                                 bool emulate_bgr565, bool emulate_a4b4g4r4) {
    switch (format) {
    case PixelFormat::A1B5G5R5_UNORM:
        std::ranges::transform(swizzle, swizzle.begin(), SwapBlueRed);
        break;
    case PixelFormat::B5G6R5_UNORM:
        if (emulate_bgr565) {
            std::ranges::transform(swizzle, swizzle.begin(), SwapBlueRed);
        }
        break;
    case PixelFormat::A5B5G5R1_UNORM:
        std::ranges::transform(swizzle, swizzle.begin(), SwapSpecial);
        break;
    case PixelFormat::G4R4_UNORM:
        std::ranges::transform(swizzle, swizzle.begin(), SwapGreenRed);
        break;
    case PixelFormat::A4B4G4R4_UNORM:
        if (emulate_a4b4g4r4) {
            std::ranges::reverse(swizzle);
        }
        break;
    default:
        break;
    }
}



[[nodiscard]] VkFormat Format(Shader::ImageFormat format) {
    switch (format) {
    case Shader::ImageFormat::Typeless:
        break;
    case Shader::ImageFormat::R8_SINT:
        return VK_FORMAT_R8_SINT;
    case Shader::ImageFormat::R8_UINT:
        return VK_FORMAT_R8_UINT;
    case Shader::ImageFormat::R16_UINT:
        return VK_FORMAT_R16_UINT;
    case Shader::ImageFormat::R16_SINT:
        return VK_FORMAT_R16_SINT;
    case Shader::ImageFormat::R32_UINT:
        return VK_FORMAT_R32_UINT;
    case Shader::ImageFormat::R32G32_UINT:
        return VK_FORMAT_R32G32_UINT;
    case Shader::ImageFormat::R32G32B32A32_UINT:
        return VK_FORMAT_R32G32B32A32_UINT;
    }
    ASSERT_MSG(false, "Invalid image format={}", format);
    return VK_FORMAT_R32_UINT;
}

void BlitScale(Scheduler& scheduler, VkImage src_image, VkImage dst_image, const ImageInfo& info,
               VkImageAspectFlags aspect_mask, const Settings::ResolutionScalingInfo& resolution,
               bool up_scaling = true) {
    const bool is_2d = info.type == ImageType::e2D;
    const auto resources = info.resources;
    const VkExtent2D extent{
        .width = info.size.width,
        .height = info.size.height,
    };
    // Depth and integer formats must use NEAREST filter for blits.
    const bool is_color{aspect_mask == VK_IMAGE_ASPECT_COLOR_BIT};
    const bool is_bilinear{is_color && !IsPixelFormatInteger(info.format)};
    const VkFilter vk_filter = is_bilinear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;

    VideoCommon::Nx2Perf::BreakSite nx2_site{VideoCommon::Nx2Perf::Counter::SiteTexBlitScale};
    scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Texture);
    scheduler.Record([dst_image, src_image, extent, resources, aspect_mask, resolution, is_2d,
                      vk_filter, up_scaling](vk::CommandBuffer cmdbuf) {
        const u32 scaled_width = resolution.ScaleUp(extent.width);
        const u32 scaled_height = is_2d ? resolution.ScaleUp(extent.height) : extent.height;
        const VkOffset2D src_size{
            .x = static_cast<s32>(up_scaling ? extent.width : scaled_width),
            .y = static_cast<s32>(up_scaling ? extent.height : scaled_height),
        };
        const VkOffset2D dst_size{
            .x = static_cast<s32>(up_scaling ? scaled_width : extent.width),
            .y = static_cast<s32>(up_scaling ? scaled_height : extent.height),
        };
        boost::container::small_vector<VkImageBlit, 4> regions;
        regions.reserve(resources.levels);
        for (s32 level = 0; level < resources.levels; level++) {
            regions.push_back({
                .srcSubresource{
                    .aspectMask = aspect_mask,
                    .mipLevel = static_cast<u32>(level),
                    .baseArrayLayer = 0,
                    .layerCount = static_cast<u32>(resources.layers),
                },
                .srcOffsets{
                    {
                        .x = 0,
                        .y = 0,
                        .z = 0,
                    },
                    {
                        .x = (std::max)(1, src_size.x >> level),
                        .y = (std::max)(1, src_size.y >> level),
                        .z = 1,
                    },
                },
                .dstSubresource{
                    .aspectMask = aspect_mask,
                    .mipLevel = static_cast<u32>(level),
                    .baseArrayLayer = 0,
                    .layerCount = static_cast<u32>(resources.layers),
                },
                .dstOffsets{
                    {
                        .x = 0,
                        .y = 0,
                        .z = 0,
                    },
                    {
                        .x = (std::max)(1, dst_size.x >> level),
                        .y = (std::max)(1, dst_size.y >> level),
                        .z = 1,
                    },
                },
            });
        }
        const VkImageSubresourceRange subresource_range{
            .aspectMask = aspect_mask,
            .baseMipLevel = 0,
            .levelCount = VK_REMAINING_MIP_LEVELS,
            .baseArrayLayer = 0,
            .layerCount = VK_REMAINING_ARRAY_LAYERS,
        };
        const std::array read_barriers{
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = src_image,
                .subresourceRange = subresource_range,
            },
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, // Discard contents
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dst_image,
                .subresourceRange = subresource_range,
            },
        };
        const std::array write_barriers{
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = 0,
                .dstAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = src_image,
                .subresourceRange = subresource_range,
            },
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dst_image,
                .subresourceRange = subresource_range,
            },
        };
        cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       0, nullptr, nullptr, read_barriers);
        cmdbuf.BlitImage(src_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_image,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, regions, vk_filter);
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, vk::PIPELINE_STAGE_GRAPHICS_COMPUTE,
                       0, nullptr, nullptr, write_barriers);
    });
}

// Uncompressed ASTC needs more video memory than a Switch 2 title leaves under a 12 GiB budget
// (Mario Kart World filled a 16 GB card's 13.5 GB budget; a 12 GB card has ~11.2 GB): there the
// textures went unbacked (garbage) and the game crashed. Use BC3 for this session.
void UseBc3ForSwitch2OnSmallCards(const Device& device) {
    using namespace Common::Literals;
    if (!Settings::CurrentProgramIsSwitch2() || device.IsOptimalAstcSupported() ||
        Settings::GetAstcRecompression() != Settings::AstcRecompression::Uncompressed) {
        return;
    }
    const u64 budget = device.GetDeviceMemoryBudget();
    const u64 memory = budget != 0 ? budget : device.GetDeviceLocalMemory();
    const char* keep = std::getenv("EDEN_NX2_KEEP_ASTC");
    if (memory >= 12_GiB || (keep != nullptr && keep[0] == '1')) {
        return;
    }
    LOG_WARNING(Render_Vulkan,
                "Switch 2 program with a {} MiB video memory budget: ASTC textures are "
                "re-compressed to BC3 for this session (uncompressed ASTC needs a 12 GiB budget). "
                "Set EDEN_NX2_KEEP_ASTC=1 to keep them uncompressed",
                memory >> 20);
    Settings::SetAstcRecompressionOverride(Settings::AstcRecompression::Bc3);
}
} // Anonymous namespace

TextureCacheRuntime::TextureCacheRuntime(const Device& device_, Scheduler& scheduler_,
                                         MemoryAllocator& memory_allocator_,
                                         StagingBufferPool& staging_buffer_pool_,
                                         BlitImageHelper& blit_image_helper_,
                                         RenderPassCache& render_pass_cache_,
                                         DescriptorPool& descriptor_pool,
                                         ComputePassDescriptorQueue& compute_pass_descriptor_queue)
    : device{device_}, scheduler{scheduler_}, memory_allocator{memory_allocator_},
      staging_buffer_pool{staging_buffer_pool_}, blit_image_helper{blit_image_helper_},
      render_pass_cache{render_pass_cache_}, resolution{Settings::values.resolution_info} {
    PoolsKeptWhole().clear(); // (a new session)
    // Before anything below reads astc_recompression (passes, view formats).
    UseBc3ForSwitch2OnSmallCards(device);
    // Huge ASTC arrays always decode on the GPU (IsHugeAstcArray), whatever the decode setting.
    if (Settings::values.accelerate_astc.GetValue() == Settings::AstcDecodeMode::Gpu ||
        !device.IsOptimalAstcSupported()) {
        astc_decoder_pass.emplace(device, scheduler, descriptor_pool, staging_buffer_pool,
                                  compute_pass_descriptor_queue, memory_allocator);
        if (Settings::GetAstcRecompression() != Settings::AstcRecompression::Uncompressed) {
            bc_encoder_pass.emplace(device, scheduler, descriptor_pool,
                                    compute_pass_descriptor_queue);
        }
    }
    if (!device.IsKhrImageFormatListSupported()) {
        return;
    }
    for (size_t index_a = 0; index_a < VideoCore::Surface::MaxPixelFormat; index_a++) {
        const auto image_format = static_cast<PixelFormat>(index_a);
        if (IsPixelFormatASTC(image_format) && !device.IsOptimalAstcSupported()) {
            view_formats[index_a].push_back(VK_FORMAT_A8B8G8R8_UNORM_PACK32);
        }
        for (size_t index_b = 0; index_b < VideoCore::Surface::MaxPixelFormat; index_b++) {
            const auto view_format = static_cast<PixelFormat>(index_b);
            if (VideoCore::Surface::IsViewCompatible(image_format, view_format, false, true)) {
                const auto view_info =
                    MaxwellToVK::SurfaceFormat(device, FormatType::Optimal, true, view_format);
                view_formats[index_a].push_back(view_info.format);
            }
        }
    }

    if (Settings::values.gpu_unswizzle_enabled.GetValue()) {
        bl3d_unswizzle_pass.emplace(device, scheduler, descriptor_pool,
                                   staging_buffer_pool, compute_pass_descriptor_queue);
    }
    if (VideoCommon::Coh::xfer_on) {
        bl_copy_pass.emplace(device, scheduler, descriptor_pool, compute_pass_descriptor_queue);
    }
}

bool TextureCacheRuntime::Finish() {
    return scheduler.Finish();
}

StagingBufferRef TextureCacheRuntime::UploadStagingBuffer(size_t size, bool deferred) {
#ifdef NX2_COH_DIAG
    bool returned{};
    SCOPE_EXIT {
        if (!returned) VideoCommon::L5::Note(VideoCommon::L5::StageException, VideoCommon::L5::site, size);
    };
    const auto map = staging_buffer_pool.Request(size, MemoryUsage::Upload, deferred);
    returned = true;
    VideoCommon::L5::Stage(size, map.mapped_span.size(), map.buffer && map.mapped_span.data());
    return map;
#else
    return staging_buffer_pool.Request(size, MemoryUsage::Upload, deferred);
#endif
}

StagingBufferRef TextureCacheRuntime::DownloadStagingBuffer(size_t size, bool deferred) {
    return staging_buffer_pool.Request(size, MemoryUsage::Download, deferred);
}

bool TextureCacheRuntime::ReserveStaging(size_t size, bool may_flush) {
    return staging_buffer_pool.Reserve(size, may_flush);
}

u64 TextureCacheRuntime::StagingBudget() const noexcept {
    return staging_buffer_pool.Budget();
}

void TextureCacheRuntime::FreeDeferredStagingBuffer(StagingBufferRef& ref) {
    staging_buffer_pool.FreeDeferred(ref);
}

bool TextureCacheRuntime::ShouldReinterpret(Image& dst, Image& src) {
    if (VideoCore::Surface::GetFormatType(dst.info.format) ==
            VideoCore::Surface::SurfaceType::DepthStencil &&
        !device.IsExtShaderStencilExportSupported()) {
        return true;
    }

    if (VideoCore::Surface::GetFormatType(src.info.format) ==
            VideoCore::Surface::SurfaceType::DepthStencil &&
        !device.IsExtShaderStencilExportSupported()) {
        return true;
    }

    if (dst.info.format == PixelFormat::D32_FLOAT_S8_UINT ||
        src.info.format == PixelFormat::D32_FLOAT_S8_UINT) {
        return true;
    }
    return false;
}

VkBuffer TextureCacheRuntime::GetTemporaryBuffer(size_t needed_size) {
    const auto level = (8 * sizeof(size_t)) - std::countl_zero(needed_size - 1ULL);
    if (buffers[level]) {
        return *buffers[level];
    }
    const auto new_size = Common::NextPow2(needed_size);
    static constexpr VkBufferUsageFlags flags =
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
        VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT;
    const VkBufferCreateInfo temp_ci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = new_size,
        .usage = flags,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    buffers[level] = memory_allocator.CreateBuffer(temp_ci, MemoryUsage::DeviceLocal);
    return *buffers[level];
}

VkImageView TextureCacheRuntime::GetOrCreateResolveShadow(VkImage msaa_image, VkFormat format,
                                                          VkExtent2D extent, u32 layers,
                                                          VkImageAspectFlags aspect_mask) {
    ResolveShadow& shadow = resolve_shadows[msaa_image];
    if (shadow.image && shadow.format == format && shadow.extent.width == extent.width &&
        shadow.extent.height == extent.height && shadow.layers == layers &&
        shadow.aspect_mask == aspect_mask) {
        return *shadow.view;
    }
    VkImageUsageFlags shadow_usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if ((aspect_mask & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0) {
        shadow_usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    } else {
        shadow_usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    }
    if (shadow.image) {
        pending_resolve_shadows.emplace_back(scheduler.CurrentTick(), std::move(shadow));
    }
    shadow.image = memory_allocator.CreateImage(VkImageCreateInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = format,
        .extent = {extent.width, extent.height, 1},
        .mipLevels = 1,
        .arrayLayers = layers,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = shadow_usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    });
    shadow.view = device.GetLogical().CreateImageView(VkImageViewCreateInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .image = *shadow.image,
        .viewType = layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
        .format = format,
        .components{},
        .subresourceRange{
            .aspectMask = aspect_mask,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = layers,
        },
    });
    shadow.format = format;
    shadow.extent = extent;
    shadow.layers = layers;
    shadow.aspect_mask = aspect_mask;
    shadow.up_to_date = false;
    return *shadow.view;
}

const TextureCacheRuntime::ResolveShadow* TextureCacheRuntime::GetValidResolveShadow(
    VkImage msaa_image) const {
    const auto it = resolve_shadows.find(msaa_image);
    if (it == resolve_shadows.end() || !it->second.up_to_date || !it->second.image) {
        return nullptr;
    }
    return &it->second;
}

VkImage TextureCacheRuntime::ResolveShadowImage(VkImage msaa_image) const {
    const auto it = resolve_shadows.find(msaa_image);
    return it == resolve_shadows.end() ? VK_NULL_HANDLE : *it->second.image;
}

void TextureCacheRuntime::MarkResolveShadowUpToDate(VkImage msaa_image) {
    const auto it = resolve_shadows.find(msaa_image);
    if (it != resolve_shadows.end()) {
        it->second.up_to_date = true;
    }
}

void TextureCacheRuntime::InvalidateResolveShadow(VkImage msaa_image) {
    const auto it = resolve_shadows.find(msaa_image);
    if (it != resolve_shadows.end()) {
        it->second.up_to_date = false;
    }
}

void TextureCacheRuntime::EraseResolveShadow(VkImage msaa_image) {
    const auto it = resolve_shadows.find(msaa_image);
    if (it == resolve_shadows.end()) {
        return;
    }
    if (it->second.image) {
        pending_resolve_shadows.emplace_back(scheduler.CurrentTick(), std::move(it->second));
    }
    resolve_shadows.erase(it);
}

void TextureCacheRuntime::BarrierFeedbackLoop() {
    // The loop samples the depth/stencil attachment. Unless the active pass changed it, its
    // memory still holds what the pass loaded (on TBDR the tile is stored only at the end).
    if (scheduler.IsRenderPassActive() && !scheduler.RenderPassDepthStencilWritten()) {
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::FeedbackSkipped);
        return;
    }
    VideoCommon::Nx2Perf::BreakSite nx2_site{VideoCommon::Nx2Perf::Counter::SiteTexFeedback};
    scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Texture);
}

void TextureCacheRuntime::ReinterpretImage(Image& dst, Image& src,
                                           std::span<const VideoCommon::ImageCopy> copies) {
    if (ENABLE_MSAA_RESOLVE_CONSUME) {
        InvalidateResolveShadow(dst.Handle());
    }
    boost::container::small_vector<VkBufferImageCopy, 16> vk_in_copies(copies.size());
    boost::container::small_vector<VkBufferImageCopy, 16> vk_out_copies(copies.size());
    const VkImageAspectFlags src_aspect_mask = src.AspectMask();
    const VkImageAspectFlags dst_aspect_mask = dst.AspectMask();
    // A VkBufferImageCopy region may name only one aspect (VUID-VkBufferImageCopy-aspectMask-09103):
    // a combined depth-stencil image is reinterpreted through its depth aspect only (upstream:
    // device loss on NVIDIA). Stencil is not carried through.
    const auto copy_aspect = [](VkImageAspectFlags mask) {
        return mask == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)
                   ? VkImageAspectFlags{VK_IMAGE_ASPECT_DEPTH_BIT}
                   : mask;
    };
    const VkImageAspectFlags src_copy_aspect = copy_aspect(src_aspect_mask);
    const VkImageAspectFlags dst_copy_aspect = copy_aspect(dst_aspect_mask);

    const auto bpp_in = BytesPerBlock(src.info.format) / DefaultBlockWidth(src.info.format);
    const auto bpp_out = BytesPerBlock(dst.info.format) / DefaultBlockWidth(dst.info.format);
    std::ranges::transform(copies, vk_in_copies.begin(),
                           [src_copy_aspect, bpp_in, bpp_out](const auto& copy) {
                               auto copy2 = copy;
                               copy2.src_offset.x = (bpp_out * copy.src_offset.x) / bpp_in;
                               copy2.extent.width = (bpp_out * copy.extent.width) / bpp_in;
                               return MakeBufferImageCopy(copy2, true, src_copy_aspect);
                           });
    std::ranges::transform(copies, vk_out_copies.begin(), [dst_copy_aspect](const auto& copy) {
        return MakeBufferImageCopy(copy, false, dst_copy_aspect);
    });
    const u32 img_bpp = BytesPerBlock(dst.info.format);
    size_t total_size = 0;
    for (const auto& copy : copies) {
        total_size += copy.extent.width * copy.extent.height * copy.extent.depth * img_bpp;
    }
    const VkBuffer copy_buffer = GetTemporaryBuffer(total_size);
    const VkImage dst_image = dst.Handle();
    const VkImage src_image = src.Handle();
    scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Texture);
    scheduler.Record([dst_image, src_image, copy_buffer, src_aspect_mask, dst_aspect_mask,
                      vk_in_copies, vk_out_copies](vk::CommandBuffer cmdbuf) {
        RangedBarrierRange dst_range;
        RangedBarrierRange src_range;
        for (const VkBufferImageCopy& copy : vk_in_copies) {
            src_range.AddLayers(copy.imageSubresource);
        }
        for (const VkBufferImageCopy& copy : vk_out_copies) {
            dst_range.AddLayers(copy.imageSubresource);
        }
        static constexpr VkMemoryBarrier READ_BARRIER{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        };
        static constexpr VkMemoryBarrier WRITE_BARRIER{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        };
        const std::array pre_barriers{
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = src_image,
                .subresourceRange = src_range.SubresourceRange(src_aspect_mask),
            },
        };
        const std::array middle_in_barrier{
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = 0,
                .dstAccessMask = 0,
                .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = src_image,
                .subresourceRange = src_range.SubresourceRange(src_aspect_mask),
            },
        };
        const std::array middle_out_barrier{
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dst_image,
                .subresourceRange = dst_range.SubresourceRange(dst_aspect_mask),
            },
        };
        const std::array post_barriers{
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                 VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                 VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dst_image,
                .subresourceRange = dst_range.SubresourceRange(dst_aspect_mask),
            },
        };
        cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       0, {}, {}, pre_barriers);

        cmdbuf.CopyImageToBuffer(src_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, copy_buffer,
                                 vk_in_copies);
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, vk::PIPELINE_STAGE_GRAPHICS_COMPUTE,
                       0, WRITE_BARRIER, nullptr, middle_in_barrier);

        cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       0, READ_BARRIER, {}, middle_out_barrier);
        // middle_out_barrier moved dst to TRANSFER_DST_OPTIMAL
        // (VUID-vkCmdCopyBufferToImage-dstImageLayout-00180).
        cmdbuf.CopyBufferToImage(copy_buffer, dst_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 vk_out_copies);
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                       0, {}, {}, post_barriers);
    });
}

void TextureCacheRuntime::BlitImage(Framebuffer* dst_framebuffer, ImageView& dst, ImageView& src,
                                    const Region2D& dst_region, const Region2D& src_region,
                                    Tegra::Engines::Fermi2D::Filter filter,
                                    Tegra::Engines::Fermi2D::Operation operation) {
    const VkImageAspectFlags aspect_mask = ImageAspectMask(src.format);
    const bool is_dst_msaa = dst.Samples() != VK_SAMPLE_COUNT_1_BIT;
    const bool is_src_msaa = src.Samples() != VK_SAMPLE_COUNT_1_BIT;
    if (aspect_mask != ImageAspectMask(dst.format)) {
        UNIMPLEMENTED_MSG("Incompatible blit from format {} to {}", src.format, dst.format);
        return;
    }
    if (aspect_mask == VK_IMAGE_ASPECT_COLOR_BIT && !is_src_msaa && !is_dst_msaa) {
        blit_image_helper.BlitColor(dst_framebuffer, src, dst_region, src_region, filter,
                                    operation);
        return;
    }
    ASSERT(src.format == dst.format);
    if (is_src_msaa && !is_dst_msaa &&
        (aspect_mask & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0) {
        if ((aspect_mask & VK_IMAGE_ASPECT_DEPTH_BIT) == 0) {
            UNIMPLEMENTED_MSG("Stencil-only MSAA resolve is not supported");
            return;
        }
        blit_image_helper.ResolveDepthStencil(dst_framebuffer, src, dst_region, src_region);
        return;
    }
    if (aspect_mask == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) {
        const auto format = src.format;
        const auto can_blit_depth_stencil = [this, format] {
            switch (format) {
            case VideoCore::Surface::PixelFormat::D24_UNORM_S8_UINT:
            case VideoCore::Surface::PixelFormat::S8_UINT_D24_UNORM:
                return device.IsBlitDepth24Stencil8Supported();
            case VideoCore::Surface::PixelFormat::D32_FLOAT_S8_UINT:
                return device.IsBlitDepth32Stencil8Supported();
            default:
                UNREACHABLE();
            }
        }();
        // Use shader-based depth/stencil blits if hardware doesn't support the format
        // Note: MSAA resolves (MSAA->single) use vkCmdResolveImage which works fine
        if (!can_blit_depth_stencil) {
            UNIMPLEMENTED_IF(is_src_msaa || is_dst_msaa);
            blit_image_helper.BlitDepthStencil(dst_framebuffer, src, dst_region, src_region,
                                               filter, operation);
            return;
        }
    }
    ASSERT(!(is_dst_msaa && !is_src_msaa));
    ASSERT(operation == Fermi2D::Operation::SrcCopy);

    const bool is_msaa_to_msaa = is_src_msaa && is_dst_msaa;
    if (is_msaa_to_msaa && aspect_mask == VK_IMAGE_ASPECT_COLOR_BIT) {
        blit_image_helper.BlitColorMSAA(dst_framebuffer, src, dst_region, src_region);
        return;
    }
    if (is_msaa_to_msaa) {
        blit_image_helper.BlitDepthStencilMSAA(dst_framebuffer, src, dst_region, src_region);
        return;
    }

    const bool is_resolve = is_src_msaa && !is_dst_msaa;
    if (is_resolve && !HaveSameExtent(dst_region, src_region)) {
        blit_image_helper.BlitColorMSAA(dst_framebuffer, src, dst_region, src_region);
        return;
    }

    const VkImage dst_image = dst.ImageHandle();
    const VkImage src_image = src.ImageHandle();
    const VkImageSubresourceLayers dst_layers = MakeSubresourceLayers(&dst);
    const VkImageSubresourceLayers src_layers = MakeSubresourceLayers(&src);
    // A blit inside one image (a mip chain, say) keeps it in GENERAL: moving the whole image to
    // TRANSFER_DST_OPTIMAL would leave the source levels in another layout than the blit reads
    // (upstream d514ee0665).
    const VkImageLayout dst_layout =
        src_image == dst_image ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    VideoCommon::Nx2Perf::BreakSite nx2_site{VideoCommon::Nx2Perf::Counter::SiteTexBlit};
    scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Texture);
    scheduler.Record([filter, dst_region, src_region, dst_image, src_image, dst_layers, src_layers,
                      aspect_mask, is_resolve, dst_layout](vk::CommandBuffer cmdbuf) {
        const std::array read_barriers{
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = src_image,
                .subresourceRange{
                    .aspectMask = aspect_mask,
                    .baseMipLevel = 0,
                    .levelCount = VK_REMAINING_MIP_LEVELS,
                    .baseArrayLayer = 0,
                    .layerCount = VK_REMAINING_ARRAY_LAYERS,
                },
            },
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = dst_layout,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dst_image,
                .subresourceRange{
                    .aspectMask = aspect_mask,
                    .baseMipLevel = 0,
                    .levelCount = VK_REMAINING_MIP_LEVELS,
                    .baseArrayLayer = 0,
                    .layerCount = VK_REMAINING_ARRAY_LAYERS,
                },
            },
        };
        VkImageMemoryBarrier write_barrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                             VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                             VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                             VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = dst_layout,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = dst_image,
            .subresourceRange{
                .aspectMask = aspect_mask,
                .baseMipLevel = 0,
                .levelCount = VK_REMAINING_MIP_LEVELS,
                .baseArrayLayer = 0,
                .layerCount = VK_REMAINING_ARRAY_LAYERS,
            },
        };
        cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       0, nullptr, nullptr, read_barriers);
        if (is_resolve) {
            cmdbuf.ResolveImage(src_image, VK_IMAGE_LAYOUT_GENERAL, dst_image, dst_layout,
                                MakeImageResolve(dst_region, src_region, dst_layers, src_layers));
        } else {
            const bool is_linear = filter == Fermi2D::Filter::Bilinear;
            const VkFilter vk_filter = is_linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
            cmdbuf.BlitImage(
                src_image, VK_IMAGE_LAYOUT_GENERAL, dst_image, dst_layout,
                MakeImageBlit(dst_region, src_region, dst_layers, src_layers), vk_filter);
        }
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                       0, write_barrier);
    });
}

void TextureCacheRuntime::ConvertImage(Framebuffer* dst, ImageView& dst_view, ImageView& src_view) {
    if (!dst->RenderPass()) {
        return;
    }

    switch (dst_view.format) {
    case PixelFormat::R16_UNORM:
        if (src_view.format == PixelFormat::D16_UNORM) {
            return blit_image_helper.ConvertD16ToR16(dst, src_view);
        }
        break;
    case PixelFormat::A8B8G8R8_SRGB:
    case PixelFormat::B8G8R8A8_SRGB:
    case PixelFormat::B8G8R8A8_UNORM:
        if (src_view.format == PixelFormat::D32_FLOAT) {
            return blit_image_helper.ConvertD32FToABGR8(dst, src_view);
        }
        break;
    case PixelFormat::A8B8G8R8_UNORM:
        if (src_view.format == PixelFormat::X8_D24_UNORM) {
            return blit_image_helper.ConvertX8D24ToABGR8(dst, src_view);
        }
        if (src_view.format == PixelFormat::S8_UINT_D24_UNORM) {
            return blit_image_helper.ConvertD24S8ToABGR8(dst, src_view);
        }
        if (src_view.format == PixelFormat::D24_UNORM_S8_UINT) {
            return blit_image_helper.ConvertS8D24ToABGR8(dst, src_view);
        }
        if (src_view.format == PixelFormat::D32_FLOAT) {
            return blit_image_helper.ConvertD32FToABGR8(dst, src_view);
        }
        break;
    case PixelFormat::R32_FLOAT:
        if (src_view.format == PixelFormat::D32_FLOAT) {
            return blit_image_helper.ConvertD32ToR32(dst, src_view);
        }
        break;
    case PixelFormat::D16_UNORM:
        if (src_view.format == PixelFormat::R16_UNORM) {
            return blit_image_helper.ConvertR16ToD16(dst, src_view);
        }
        break;
    case PixelFormat::X8_D24_UNORM:
        if (src_view.format == PixelFormat::A8B8G8R8_UNORM) {
            return blit_image_helper.ConvertABGR8ToX8D24(dst, src_view);
        }
        break;
    case PixelFormat::S8_UINT_D24_UNORM:
        if (src_view.format == PixelFormat::A8B8G8R8_UNORM ||
            src_view.format == PixelFormat::B8G8R8A8_UNORM) {
            return blit_image_helper.ConvertABGR8ToD24S8(dst, src_view);
        }
        break;
    case PixelFormat::D32_FLOAT:
        if (src_view.format == PixelFormat::A8B8G8R8_UNORM ||
            src_view.format == PixelFormat::B8G8R8A8_UNORM ||
            src_view.format == PixelFormat::A8B8G8R8_SRGB ||
            src_view.format == PixelFormat::B8G8R8A8_SRGB) {
            return blit_image_helper.ConvertABGR8ToD32F(dst, src_view);
        }
        if (src_view.format == PixelFormat::R32_FLOAT) {
            return blit_image_helper.ConvertR32ToD32(dst, src_view);
        }
        break;
    case PixelFormat::D24_UNORM_S8_UINT:
        if (src_view.format == PixelFormat::A8B8G8R8_UNORM ||
            src_view.format == PixelFormat::B8G8R8A8_UNORM ||
            src_view.format == PixelFormat::A8B8G8R8_SRGB ||
            src_view.format == PixelFormat::B8G8R8A8_SRGB) {
            return blit_image_helper.ConvertABGR8ToD24S8(dst, src_view);
        }
        break;
    default:
        break;
    }

    if (src_view.format == PixelFormat::D32_FLOAT &&
        VideoCore::Surface::GetFormatType(dst_view.format) == SurfaceType::ColorTexture &&
        (dst_view.format == PixelFormat::B5G6R5_UNORM ||
         Settings::values.fix_bloom_effects.GetValue())) {
        const Region2D region{
            .start = {0, 0},
            .end = {static_cast<s32>(dst->RenderArea().width),
                    static_cast<s32>(dst->RenderArea().height)},
        };
        return blit_image_helper.BlitColor(dst, src_view, region, region,
                                        Tegra::Engines::Fermi2D::Filter::Point,
                                        Tegra::Engines::Fermi2D::Operation::SrcCopy);
    }

    LOG_DEBUG(Render_Vulkan, "Unimplemented texture conversion from {} to {} format type", src_view.format, dst_view.format);
}

VkFormat TextureCacheRuntime::GetSupportedFormat(VkFormat requested_format,
                                                VkFormatFeatureFlags required_features) const {
    if (requested_format == VK_FORMAT_A8B8G8R8_SRGB_PACK32 &&
        (required_features & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
        // Force valid depth format when sRGB requested in depth context
        return VK_FORMAT_D24_UNORM_S8_UINT;
    }
    return requested_format;
}

// Helper functions for format compatibility checks
bool TextureCacheRuntime::IsFormatDitherable(PixelFormat format) {
    switch (format) {
    case PixelFormat::B8G8R8A8_UNORM:
    case PixelFormat::A8B8G8R8_UNORM:
    case PixelFormat::B8G8R8A8_SRGB:
    case PixelFormat::A8B8G8R8_SRGB:
        return true;
    default:
        return false;
    }
}

bool TextureCacheRuntime::IsFormatScalable(PixelFormat format) {
    switch (format) {
    case PixelFormat::B8G8R8A8_UNORM:
    case PixelFormat::A8B8G8R8_UNORM:
    case PixelFormat::R16G16B16A16_FLOAT:
    case PixelFormat::R32G32B32A32_FLOAT:
        return true;
    default:
        return false;
    }
}

void TextureCacheRuntime::CopyImage(Image& dst, Image& src,
                                    std::span<const VideoCommon::ImageCopy> copies) {
    if (ENABLE_MSAA_RESOLVE_CONSUME) {
        InvalidateResolveShadow(dst.Handle());
    }
    // As per the size-compatible formats section of vulkan, copy manually via ReinterpretImage
    // these images that aren't size-compatible
    if (BytesPerBlock(src.info.format) != BytesPerBlock(dst.info.format)) {
#ifdef _WIN32
        // On Windows, linear images cause device loss when used in image copies.
        // Tested with TitleID: 0x010067300059A00 (Mario + Rabbids Kingdom Battle)
        if (src.info.type == ImageType::Linear || dst.info.type == ImageType::Linear) {
            return;
        }
#endif
        auto oneCopy = VideoCommon::ImageCopy{
            .src_offset = VideoCommon::Offset3D(0, 0, 0),
            .dst_offset = VideoCommon::Offset3D(0, 0, 0),
            .extent = dst.info.size
        };
        return ReinterpretImage(dst, src, std::span{&oneCopy, 1});
    }
    boost::container::small_vector<VkImageCopy, 16> vk_copies(copies.size());
    const VkImageAspectFlags aspect_mask = dst.AspectMask();
    ASSERT(aspect_mask == src.AspectMask());

    std::ranges::transform(copies, vk_copies.begin(), [aspect_mask](const auto& copy) {
        return MakeImageCopy(copy, aspect_mask);
    });
    const VkImage dst_image = dst.Handle();
    const VkImage src_image = src.Handle();
    if (VideoCommon::GpuCensus::On()) [[unlikely]] {
        // The images and levels of each region, and its bytes (blocks of the source format).
        const PixelFormat format = src.info.format;
        for (const VideoCommon::ImageCopy& copy : copies) {
            const u64 blocks =
                u64{Common::DivCeil(copy.extent.width, VideoCore::Surface::DefaultBlockWidth(format))} *
                Common::DivCeil(copy.extent.height, VideoCore::Surface::DefaultBlockHeight(format)) *
                copy.extent.depth * static_cast<u32>(copy.src_subresource.num_layers);
            VideoCommon::GpuCensus::NoteAliasCopy({
                .src = reinterpret_cast<u64>(src_image),
                .dst = reinterpret_cast<u64>(dst_image),
                .src_width = src.info.size.width,
                .src_height = src.info.size.height,
                .src_format = static_cast<u32>(src.info.format),
                .src_level = static_cast<u32>(copy.src_subresource.base_level),
                .dst_width = dst.info.size.width,
                .dst_height = dst.info.size.height,
                .dst_format = static_cast<u32>(dst.info.format),
                .dst_level = static_cast<u32>(copy.dst_subresource.base_level),
                .width = copy.extent.width,
                .height = copy.extent.height,
                .bytes = blocks * VideoCore::Surface::BytesPerBlock(format),
                .src_use = src.census_use,
                .dst_use = dst.census_use,
            });
        }
    }
    scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Texture);
    scheduler.Record([dst_image, src_image, aspect_mask, vk_copies](vk::CommandBuffer cmdbuf) {
        RangedBarrierRange dst_range;
        RangedBarrierRange src_range;
        for (const VkImageCopy& copy : vk_copies) {
            dst_range.AddLayers(copy.dstSubresource);
            src_range.AddLayers(copy.srcSubresource);
        }
        const std::array pre_barriers{
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = src_image,
                .subresourceRange = src_range.SubresourceRange(aspect_mask),
            },
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dst_image,
                .subresourceRange = dst_range.SubresourceRange(aspect_mask),
            },
        };
        const std::array post_barriers{
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = 0,
                .dstAccessMask = 0,
                .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = src_image,
                .subresourceRange = src_range.SubresourceRange(aspect_mask),
            },
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                 VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                 VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dst_image,
                .subresourceRange = dst_range.SubresourceRange(aspect_mask),
            },
        };
        cmdbuf.PipelineBarrier(
                VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, nullptr, nullptr, pre_barriers);
        cmdbuf.CopyImage(src_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_image,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, vk_copies);
        cmdbuf.PipelineBarrier(
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, nullptr, nullptr, post_barriers);
    });
}

void TextureCacheRuntime::CopyImageMSAA(Image& dst, Image& src,
                                        std::span<const VideoCommon::ImageCopy> copies) {
    const bool msaa_to_non_msaa = src.info.num_samples > 1 && dst.info.num_samples == 1;
    const u32 num_samples = msaa_to_non_msaa ? src.info.num_samples : dst.info.num_samples;
    if (ENABLE_MSAA_RESOLVE_CONSUME && msaa_to_non_msaa && copies.size() == 1 &&
        src.info.format == dst.info.format) {
        const VideoCommon::ImageCopy& copy = copies.front();
        const ResolveShadow* const shadow = GetValidResolveShadow(src.Handle());
        if (shadow != nullptr && shadow->aspect_mask == dst.AspectMask() &&
            copy.src_offset.x == 0 && copy.src_offset.y == 0 &&
            copy.src_subresource.base_level == 0 &&
            static_cast<u32>(copy.extent.width) <= shadow->extent.width &&
            static_cast<u32>(copy.extent.height) <= shadow->extent.height &&
            static_cast<u32>(copy.src_subresource.base_layer + copy.src_subresource.num_layers) <=
                shadow->layers) {
            const VkImageAspectFlags aspect_mask = shadow->aspect_mask;
            VkPipelineStageFlags attachment_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            VkAccessFlags attachment_write = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            VkAccessFlags attachment_read_write =
                VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            if ((aspect_mask & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0) {
                attachment_stage = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                   VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
                attachment_write = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                attachment_read_write = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            }
            const VkImage shadow_image = *shadow->image;
            const VkImage dst_image = dst.Handle();
            const VkImageCopy region{
                .srcSubresource{
                    .aspectMask = aspect_mask,
                    .mipLevel = 0,
                    .baseArrayLayer = static_cast<u32>(copy.src_subresource.base_layer),
                    .layerCount = static_cast<u32>(copy.src_subresource.num_layers),
                },
                .srcOffset = {0, 0, 0},
                .dstSubresource{
                    .aspectMask = aspect_mask,
                    .mipLevel = static_cast<u32>(copy.dst_subresource.base_level),
                    .baseArrayLayer = static_cast<u32>(copy.dst_subresource.base_layer),
                    .layerCount = static_cast<u32>(copy.dst_subresource.num_layers),
                },
                .dstOffset = {copy.dst_offset.x, copy.dst_offset.y, copy.dst_offset.z},
                .extent = {copy.extent.width, copy.extent.height, 1},
            };
            scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Texture);
            scheduler.Record([shadow_image, dst_image, region, aspect_mask, attachment_stage,
                              attachment_write,
                              attachment_read_write](vk::CommandBuffer cmdbuf) {
                const std::array pre_barriers{
                    VkImageMemoryBarrier{
                        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                        .pNext = nullptr,
                        .srcAccessMask = attachment_write,
                        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .image = shadow_image,
                        .subresourceRange{aspect_mask, 0, VK_REMAINING_MIP_LEVELS, 0,
                                          VK_REMAINING_ARRAY_LAYERS},
                    },
                    VkImageMemoryBarrier{
                        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                        .pNext = nullptr,
                        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | attachment_write |
                                         VK_ACCESS_TRANSFER_WRITE_BIT,
                        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .image = dst_image,
                        .subresourceRange{aspect_mask, 0, VK_REMAINING_MIP_LEVELS, 0,
                                          VK_REMAINING_ARRAY_LAYERS},
                    },
                };
                const std::array post_barriers{
                    VkImageMemoryBarrier{
                        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                        .pNext = nullptr,
                        .srcAccessMask = 0,
                        .dstAccessMask = 0,
                        .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .image = shadow_image,
                        .subresourceRange{aspect_mask, 0, VK_REMAINING_MIP_LEVELS, 0,
                                          VK_REMAINING_ARRAY_LAYERS},
                    },
                    VkImageMemoryBarrier{
                        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                        .pNext = nullptr,
                        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | attachment_read_write |
                                         VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                        .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .image = dst_image,
                        .subresourceRange{aspect_mask, 0, VK_REMAINING_MIP_LEVELS, 0,
                                          VK_REMAINING_ARRAY_LAYERS},
                    },
                };
                cmdbuf.PipelineBarrier(attachment_stage | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       VK_PIPELINE_STAGE_TRANSFER_BIT, 0, nullptr, nullptr,
                                       pre_barriers);
                cmdbuf.CopyImage(shadow_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_image,
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, region);
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, nullptr, nullptr,
                                       post_barriers);
            });
            return;
        }
    }
    const VkImageAspectFlags dst_aspect_mask = dst.AspectMask();
    if ((dst_aspect_mask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0) {
        const bool copies_stencil = (dst_aspect_mask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0 &&
                                    device.IsExtShaderStencilExportSupported();
        blit_image_helper.CopyMSAADepth(render_pass_cache, dst.Handle(), dst.info.format,
                                        src.Handle(), src.info.format, num_samples, copies,
                                        copies_stencil, msaa_to_non_msaa);
        return;
    }
    if ((dst_aspect_mask & VK_IMAGE_ASPECT_COLOR_BIT) == 0) {
        UNIMPLEMENTED_MSG("Copying images with different samples is not supported.");
        return;
    }
    blit_image_helper.CopyMSAA(render_pass_cache, dst.Handle(), dst.info.format, src.Handle(),
                               src.info.format, num_samples, copies, msaa_to_non_msaa);
}

u64 TextureCacheRuntime::GetDeviceLocalMemory() const {
    return device.GetDeviceLocalMemory();
}

u64 TextureCacheRuntime::GetDeviceMemoryUsage() const {
    return device.GetDeviceMemoryUsage();
}

u64 TextureCacheRuntime::GetDeviceMemoryBudget() const {
    return device.GetDeviceMemoryBudget();
}

bool TextureCacheRuntime::KeepUntrimmed(const VideoCommon::ImageInfo& info,
                                        GPUVAddr gpu_addr) noexcept {
    if (ProfileTrim(*this, info, gpu_addr) == 0) {
        return false;
    }
    try {
        untrimmed_arrays.insert(gpu_addr);
    } catch (...) {
        return false; // (not recorded: the trimmed image stays rather than come back trimmed)
    }
    return true;
}

void TextureCacheRuntime::KeepWholePool(const VideoCommon::ImageInfo& info,
                                        GPUVAddr gpu_addr) noexcept {
    try {
        // (Only where the rule would make it by tile, and once.)
        if (info.resources.layers == 1 && UsesSparseLayers(device, info, gpu_addr)) {
            PoolsKeptWhole().push_back(gpu_addr);
        }
    } catch (...) {
    }
}

bool TextureCacheRuntime::IsKeptUntrimmed(GPUVAddr gpu_addr) const noexcept {
    return untrimmed_arrays.contains(gpu_addr);
}

u8 TextureCacheRuntime::TrimSkipReason(const VideoCommon::ImageInfo& info,
                                       GPUVAddr gpu_addr) const noexcept {
    // SampledTrim's tests, in its order.
    if (info.type != ImageType::e2D || info.size.depth != 1 || info.num_samples != 1 ||
        info.resources.levels <= 1 ||
        VideoCore::Surface::GetFormatType(info.format) !=
            VideoCore::Surface::SurfaceType::ColorTexture) {
        return 1;
    }
    if ((IsPixelFormatASTC(info.format) && !device.IsOptimalAstcSupported()) ||
        (IsPixelFormatBCn(info.format) && !device.IsOptimalBcnSupported())) {
        return 2;
    }
    if (Settings::values.resolution_info.active) {
        return 3;
    }
    // (4 also for a single-layer texture by tile in a GPU-only region, as SampledTrim.)
    if (Tegra::Nx2InSparseRegion(gpu_addr, VideoCommon::CalculateGuestSizeInBytes(info)) ||
        UsesSparseLayers(device, info, gpu_addr)) {
        return 4;
    }
    if (IsKeptUntrimmed(gpu_addr)) {
        return 5;
    }
    return ((std::max)(info.size.width, info.size.height) >> 1) <
                   Common::MemProfile::Get().sampled_trim_min_side
               ? 6
               : 0;
}

bool TextureCacheRuntime::CanDownloadMsaa(const VideoCommon::ImageInfo& info) const {
    const VkImageAspectFlags aspect_mask = ImageAspectMask(info.format);
    if ((aspect_mask & VK_IMAGE_ASPECT_COLOR_BIT) != 0) {
        return true;
    }
    if ((aspect_mask & VK_IMAGE_ASPECT_DEPTH_BIT) == 0) {
        return false;
    }
    if ((aspect_mask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0) {
        return device.IsExtShaderStencilExportSupported();
    }
    return true;
}

bool TextureCacheRuntime::CanReportMemoryUsage() const {
    return device.CanReportMemoryUsage();
}

u32 TextureCacheRuntime::GetMaxScaledExtent() const noexcept {
    return (std::min)({device.GetMaxImageDimension2D(), device.GetMaxFramebufferWidth(),
                       device.GetMaxFramebufferHeight()});
}

void TextureCacheRuntime::ReadMemCensusHeaps(u64& usage, u64& budget, u64& blocks,
                                             u64& allocated, u64& heap_size) const {
    Vulkan::ReadHeapBudgets(device, usage, budget, blocks, allocated, heap_size);
}

std::string TextureCacheRuntime::ReadMemCensusVmaTypes() const {
    return Vulkan::ReadVmaTypes(device);
}

void TextureCacheRuntime::LogMemoryStatistics() {
    Vulkan::LogMemoryStatistics(device);
    SparseBindStats& stats = sparse_bind_stats;
    if (device.IsSparseResidencyImageSupported(VK_IMAGE_TYPE_2D)) {
        LOG_INFO(Render_Vulkan,
                 "Sparse binds last 600 frames: {} vkQueueBindSparse, fence waits {} us (max {} "
                 "us); this run: {} cap hits, {} layers left without memory",
                 stats.bind_calls, stats.fence_wait_ns / 1000, stats.max_fence_wait_ns / 1000,
                 stats.cap_hits, stats.cap_layers);
    }
    stats.bind_calls = stats.fence_wait_ns = stats.max_fence_wait_ns = 0;
}

bool TextureCacheRuntime::UseOpaqueAstcFormat() const {
    return !device.IsOptimalAstcSupported() &&
           Settings::GetAstcRecompression() == Settings::AstcRecompression::Bc3;
}

void TextureCacheRuntime::FlushDeferredClear() {
    scheduler.FlushDeferredClear();
}

VkImage TextureCacheRuntime::AcquireMsaaScratchImage(const VkImageCreateInfo& image_ci) {
    const MsaaScratchKey key{
        .format = image_ci.format,
        .type = image_ci.imageType,
        .width = image_ci.extent.width,
        .height = image_ci.extent.height,
        .depth = image_ci.extent.depth,
        .levels = image_ci.mipLevels,
        .layers = image_ci.arrayLayers,
        .usage = image_ci.usage,
        .flags = image_ci.flags,
    };
    for (MsaaScratchImage& scratch : msaa_scratch_images) {
        if (scratch.key != key || !scheduler.IsFree(scratch.tick)) {
            continue;
        }
        scratch.tick = (std::numeric_limits<u64>::max)();
        scratch.unused_frames = 0;
        return *scratch.image;
    }
    MsaaScratchImage scratch{
        .key = key,
        .image = memory_allocator.CreateImage(image_ci),
        .tick = (std::numeric_limits<u64>::max)(),
        .unused_frames = 0,
    };
    const VkImage handle = *scratch.image;
    msaa_scratch_images.push_back(std::move(scratch));
    return handle;
}

void TextureCacheRuntime::ReleaseMsaaScratchImage(VkImage image) {
    for (MsaaScratchImage& scratch : msaa_scratch_images) {
        if (*scratch.image == image) {
            scratch.tick = scheduler.CurrentTick();
            return;
        }
    }
}

void TextureCacheRuntime::RetireSparseMemory(u64 tick, VmaAllocation allocation) {
    retired_sparse_memory.emplace_back(tick, allocation);
}

TextureCacheRuntime::~TextureCacheRuntime() {
    // The memory census's worker may hold a line to build that reads this runtime's heaps (and,
    // at level 2, device memory): it finishes first. (The texture cache, which posts those
    // jobs, is gone by now.)
    if (Common::MemCensus::Level() > 0) {
        Common::MemCensus::DrainDetail();
    }
    // What an unbind retired and no later frame came to free.
    for (const auto& [tick, allocation] : retired_sparse_memory) {
        memory_allocator.FreeSparseMemory(allocation);
    }
}

void TextureCacheRuntime::FreeRetiredSparseMemory() {
    if (Common::HostFault::GpuUnfinished()) {
        return; // (a reached tick no longer says the GPU is done: kept until the teardown)
    }
    std::erase_if(retired_sparse_memory, [this](const auto& retired) {
        if (!scheduler.IsFree(retired.first)) {
            return false;
        }
        memory_allocator.FreeSparseMemory(retired.second);
        return true;
    });
}

void TextureCacheRuntime::TestFault() {
    // EDEN_NX2_TEST_GPU_FAULT=<frame>[:worker]: at that frame an out-of-device-memory error is
    // thrown here (the thread that runs the frame), or with ":worker" from a recorded command
    // (the scheduler's worker, which then discards its chunks: later ticks are never
    // submitted). Tests the clean stop and the release of waits.
    static const std::pair<u64, bool> test = [] {
        const char* const value = std::getenv("EDEN_NX2_TEST_GPU_FAULT");
        if (value == nullptr) {
            return std::pair{u64{0}, false};
        }
        return std::pair{std::strtoull(value, nullptr, 10),
                         std::string_view{value}.ends_with(":worker")};
    }();
    if (test.first == 0) [[likely]] {
        return;
    }
    static u64 frames{};
    if (++frames != test.first) {
        return;
    }
    LOG_WARNING(Render_Vulkan, "EDEN_NX2_TEST_GPU_FAULT: frame {}, {}", frames,
                test.second ? "thrown by a recorded command" : "thrown here");
    if (test.second) {
        scheduler.Record([](vk::CommandBuffer) {
            throw vk::Exception(VK_ERROR_OUT_OF_DEVICE_MEMORY);
        });
        return;
    }
    throw vk::Exception(VK_ERROR_OUT_OF_DEVICE_MEMORY);
}

void TextureCacheRuntime::TickFrame() {
    TestFault();
    FreeRetiredSparseMemory();
    while (!pending_transcodes.empty() && scheduler.IsFree(pending_transcodes.front().tick)) {
        pending_transcodes.pop_front();
    }
    static constexpr u32 MAX_UNUSED_SCRATCH_FRAMES = 60;
    std::erase_if(msaa_scratch_images, [this](MsaaScratchImage& scratch) {
        if (!scheduler.IsFree(scratch.tick)) {
            scratch.unused_frames = 0;
            return false;
        }
        return ++scratch.unused_frames > MAX_UNUSED_SCRATCH_FRAMES;
    });
    std::erase_if(pending_resolve_shadows, [this](const auto& pending) {
        return scheduler.IsFree(pending.first);
    });
}

Image::Image(TextureCacheRuntime& runtime_, const ImageInfo& info_, GPUVAddr gpu_addr_,
             VAddr cpu_addr_)
    : VideoCommon::ImageBase(info_, gpu_addr_, cpu_addr_), scheduler{&runtime_.scheduler},
      runtime{&runtime_},
      original_image(MakeImage(runtime_.device, runtime_.memory_allocator,
                               ArrayTrimmed(runtime_, gpu_addr_, info,
                                            TrimmedHostInfo(runtime_.device, info,
                                                            host_level_offset),
                                            host_level_offset),
                               IsHugeAstcArray(runtime_.device, info)
                                   ? std::span<const VkFormat>{HugeAstcViewFormats}
                               : IsOpaqueBc1Astc(runtime_.device, info)
                                   ? std::span<const VkFormat>{OpaqueAstcViewFormats}
                                   : runtime->ViewFormats(info.format),
                               AstcHostFormat(runtime_.device, info),
                               (UsesSparseLayers(runtime_.device, info, gpu_addr_) &&
                                SparseImagesAllowed(true, info.format)) ||
                                   (IsUnwrittenSparse(info, gpu_addr_) &&
                                    SparseImagesAllowed(false, info.format)))),
      aspect_mask(ImageAspectMask(info.format)) {
    if (host_level_offset != 0) {
        VideoCommon::Nx2Diag::Note(VideoCommon::Nx2Diag::Counter::TextureTopMipsDiscarded, [&] {
            return fmt::format("image {:#x} {}x{}x{} format {}: host keeps mip levels {}+",
                               gpu_addr, info.size.width, info.size.height,
                               info.resources.layers, static_cast<u32>(info.format),
                               host_level_offset);
        });
    }
    if (original_image.IsUnbacked()) {
        flags |= VideoCommon::ImageFlagBits::Unbacked;
        const ImageInfo host_info =
            ArrayTrimmed(runtime_, gpu_addr_, info,
                         TrimmedHostInfo(runtime_.device, info, host_level_offset),
                         host_level_offset);
        const u64 texels = u64{host_info.size.width} * host_info.size.height *
                           host_info.size.depth * static_cast<u64>(host_info.resources.layers);
        const u64 bytes =
            runtime_.device.GetLogical().GetImageMemoryRequirements(*original_image).size;
        if (UsesSparseLayers(runtime_.device, info, gpu_addr_) && SparseImagesAllowed(true, info.format) &&
            InitSparseLayers()) {
            flags |= VideoCommon::ImageFlagBits::SparseLayers;
        } else if (!IsTooLargeToBack(texels, bytes)) {
            // Not too big to back (see MemoryAllocator::CreateImage): unbacked because nothing
            // was written there yet, so the first write gets it replaced.
            flags |= VideoCommon::ImageFlagBits::UnwrittenSparse;
        }
    }
    if (host_level_offset != 0) {
        flags |= VideoCommon::ImageFlagBits::TrimmedLevels;
    }
    if (IsHugeAstcArray(runtime->device, info)) {
        flags |= VideoCommon::ImageFlagBits::AcceleratedUpload;
        flags |= VideoCommon::ImageFlagBits::Converted;
        flags |= VideoCommon::ImageFlagBits::CostlyLoad;
    } else if (IsPixelFormatASTC(info.format) && !runtime->device.IsOptimalAstcSupported()) {
        switch (Settings::values.accelerate_astc.GetValue()) {
        case Settings::AstcDecodeMode::Gpu:
            if (WillUseAcceleratedAstcDecode(runtime->device, info) ||
                WillUseGpuBcnTranscode(runtime->device, info)) {
                flags |= VideoCommon::ImageFlagBits::AcceleratedUpload;
            }
            break;
        case Settings::AstcDecodeMode::CpuAsynchronous:
            flags |= VideoCommon::ImageFlagBits::AsynchronousDecode;
            break;
        default:
            break;
        }
        flags |= VideoCommon::ImageFlagBits::Converted;
        flags |= VideoCommon::ImageFlagBits::CostlyLoad;
    }
    if (IsPixelFormatBCn(info.format) && !runtime->device.IsOptimalBcnSupported()) {
        flags |= VideoCommon::ImageFlagBits::Converted;
        flags |= VideoCommon::ImageFlagBits::CostlyLoad;
    }
    if (runtime->device.HasDebuggingToolAttached()) {
        original_image.SetObjectNameEXT(VideoCommon::Name(*this).c_str());
    }
    current_image = &Image::original_image;
    const s32 host_levels = info.resources.levels - static_cast<s32>(host_level_offset);
    storage_image_views.resize(host_levels);
    if (WillUseAcceleratedAstcDecode(runtime->device, info)) {
        const auto& device = runtime->device.GetLogical();
        const VkFormat storage_format = VK_FORMAT_A8B8G8R8_UNORM_PACK32;
        for (s32 level = 0; level < host_levels; ++level) {
            storage_image_views[level] =
                MakeStorageView(device, level, *original_image, storage_format);
        }
    }
}

Image::Image(const VideoCommon::NullImageParams& params) : VideoCommon::ImageBase{params} {}

Image::~Image() {
    if (ENABLE_MSAA_RESOLVE_CONSUME && runtime != nullptr) {
        if (original_image) {
            runtime->EraseResolveShadow(*original_image);
        }
        if (scaled_image) {
            runtime->EraseResolveShadow(*scaled_image);
        }
    }
}

void Image::AllocateComputeUnswizzleBuffer(u32 max_slices) {
    using VideoCore::Surface::BytesPerBlock;

    const u32 block_bytes  = BytesPerBlock(info.format); // 8 for BC1, 16 for BC6H
    const u32 block_width  = 4;
    const u32 block_height = 4;

    // BCn is 4x4x1 blocks
    const u32 blocks_x = (info.size.width  + block_width  - 1) / block_width;
    const u32 blocks_y = (info.size.height + block_height - 1) / block_height;
    const u32 blocks_z = (std::min)(max_slices, info.size.depth);

    const u64 block_count =
        static_cast<u64>(blocks_x) *
        static_cast<u64>(blocks_y) *
        static_cast<u64>(blocks_z);

    const VkDeviceSize required_size = block_count * block_bytes;
    if (has_compute_unswizzle_buffer && required_size <= compute_unswizzle_buffer_size) {
        return;
    }

    compute_unswizzle_buffer_size = required_size;

    VkBufferCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = compute_unswizzle_buffer_size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };

    compute_unswizzle_buffer =
        runtime->memory_allocator.CreateBuffer(ci, MemoryUsage::DeviceLocal);

    has_compute_unswizzle_buffer = true;
}

void Image::UploadMemory(VkBuffer buffer, VkDeviceSize offset,
                         std::span<const VideoCommon::BufferImageCopy> copies) {
#ifdef NX2_COH_DIAG
    namespace L5 = VideoCommon::L5;
    L5::Timer l5_record{L5::Record};
    L5::Note(L5::ImageUpload, gpu_addr, copies.size(), L5::site);
    if (copies.empty()) L5::Note(L5::EmptyCopies, gpu_addr, 0, L5::site);
    bool l5_recorded{};
    SCOPE_EXIT {
        if (!l5_recorded) L5::Note(L5::NoRecord, gpu_addr, copies.size(), L5::site);
    };
#endif
    u64 bytes = 0;
    if (VideoCommon::Nx2Perf::enabled) {
        for (const auto& copy : copies) {
            bytes += copy.buffer_size;
        }
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::Uploads);
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::UploadBytes, bytes);
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::UploadTex);
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::UploadTexBytes, bytes);
    }
    // Perf mode: the pass ends below are image uploads (Nx2Perf::UploadBreak).
    const VideoCommon::Nx2Perf::UploadBreakScope break_note{
        {.bytes = bytes, .addr = gpu_addr, .texture = true}};
    // TODO: Move this to another API
    if (ENABLE_MSAA_RESOLVE_CONSUME && runtime != nullptr) {
        runtime->InvalidateResolveShadow(Handle());
    }
    const bool is_rescaled = True(flags & ImageFlagBits::Rescaled);
    if (is_rescaled) {
        ScaleDown(true);
    }

    const bool msaa_upload_is_depth = (aspect_mask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
    const bool wants_msaa_upload = info.num_samples > 1
        && ((aspect_mask & VK_IMAGE_ASPECT_COLOR_BIT) != 0 || msaa_upload_is_depth);

    if (wants_msaa_upload) {
        const bool msaa_upload_copies_stencil =
            msaa_upload_is_depth && (aspect_mask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0 &&
            runtime->device.IsExtShaderStencilExportSupported();
        VkImageAspectFlags upload_aspect_mask = aspect_mask;
        if (msaa_upload_is_depth) {
            upload_aspect_mask = VK_IMAGE_ASPECT_DEPTH_BIT;
            if (msaa_upload_copies_stencil) {
                upload_aspect_mask |= VK_IMAGE_ASPECT_STENCIL_BIT;
            }
        }
        const VkImageCreateInfo image_ci = MakeMsaaScratchImageCreateInfo(
            runtime->device, info, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        const VkImage temp_vk_image = runtime->AcquireMsaaScratchImage(image_ci);

        scheduler->RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Upload);
        auto vk_copies = TransformBufferImageCopies(copies, offset, upload_aspect_mask);
        const VkBuffer src_buffer = buffer;
        const VkImageAspectFlags vk_aspect_mask = upload_aspect_mask;

        scheduler->Record([src_buffer, temp_vk_image, vk_aspect_mask,
                           vk_copies](vk::CommandBuffer cmdbuf) {
            CopyBufferToImage(cmdbuf, src_buffer, temp_vk_image, vk_aspect_mask, false, vk_copies);
        });

        const auto [samples_x, samples_y] = VideoCommon::SamplesLog2(info.num_samples);
        boost::container::small_vector<VideoCommon::ImageCopy, 16> image_copies;
        image_copies.reserve(copies.size());
        for (const auto& copy : copies) {
            VideoCommon::ImageCopy image_copy{};
            image_copy.src_offset = {0, 0, 0};
            image_copy.dst_offset = {copy.image_offset.x >> samples_x,
                                     copy.image_offset.y >> samples_y, copy.image_offset.z};
            image_copy.src_subresource = copy.image_subresource;
            image_copy.dst_subresource = copy.image_subresource;
            image_copy.extent = {copy.image_extent.width >> samples_x,
                                 copy.image_extent.height >> samples_y, copy.image_extent.depth};
            image_copies.push_back(image_copy);
        }

        if (msaa_upload_is_depth) {
            runtime->blit_image_helper.CopyMSAADepth(runtime->render_pass_cache, Handle(),
                                                     info.format, temp_vk_image, info.format,
                                                     info.num_samples,
                                                     {image_copies.data(), image_copies.size()},
                                                     msaa_upload_copies_stencil, false);
        } else {
            runtime->blit_image_helper.CopyMSAA(runtime->render_pass_cache, Handle(), info.format,
                                                temp_vk_image, info.format, info.num_samples,
                                                {image_copies.data(), image_copies.size()}, false);
        }
        initialized = true;
        runtime->ReleaseMsaaScratchImage(temp_vk_image);
#ifdef NX2_COH_DIAG
        l5_recorded = true;
        L5::Recorded(this, bytes, !copies.empty());
#endif

        if (is_rescaled) {
            ScaleUp();
        }
        return;
    }

    if (info.num_samples > 1) {
        if (is_rescaled) {
            ScaleUp();
        }
        return;
    }

    scheduler->RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Upload);
    auto vk_copies = TransformBufferImageCopies(copies, offset, aspect_mask);
    const VkBuffer src_buffer = buffer;
    const VkImage vk_image = *original_image;
    const VkImageAspectFlags vk_aspect_mask = aspect_mask;
    const bool was_initialized = std::exchange(initialized, true);

    scheduler->Record([src_buffer, vk_image, vk_aspect_mask, was_initialized,
                       vk_copies](vk::CommandBuffer cmdbuf) {
        CopyBufferToImage(cmdbuf, src_buffer, vk_image, vk_aspect_mask, was_initialized, vk_copies);
    });
#ifdef NX2_COH_DIAG
    l5_recorded = true;
    L5::Recorded(this, bytes, !copies.empty());
#endif

    if (is_rescaled) {
        ScaleUp();
    }
}

void Image::UploadMemory(const StagingBufferRef& map, std::span<const BufferImageCopy> copies) {
    UploadMemory(map.buffer, map.offset, copies);
}

void Image::DownloadMemory(VkBuffer buffer, size_t offset,
                           std::span<const VideoCommon::BufferImageCopy> copies) {
    std::array buffer_handles{
        buffer,
    };
    std::array buffer_offsets{
        offset,
    };
    DownloadMemory(buffer_handles, buffer_offsets, copies);
}

void Image::DownloadMemory(std::span<VkBuffer> buffers_span, std::span<size_t> offsets_span,
                            std::span<const VideoCommon::BufferImageCopy> copies) {
    if (VideoCommon::Nx2Perf::enabled) { // copycensus: image downloads and their bytes
        u64 bytes = 0;
        for (const auto& copy : copies) {
            bytes += copy.buffer_size;
        }
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::CcTexDownload);
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::CcTexDownloadBytes, bytes);
    }
    if (!original_image) {
        LOG_CRITICAL(Render_Vulkan, "Missing image at download: gpu={:#x}, cpu={:#x}, type={}, format={}, flags={:#x}, size={}, dimensions={}x{}",
                     gpu_addr, cpu_addr, static_cast<u32>(info.type), static_cast<u32>(info.format),
                     static_cast<u32>(flags), unswizzled_size_bytes, info.size.width, info.size.height);
    }
    const bool is_rescaled = True(flags & ImageFlagBits::Rescaled);
    if (is_rescaled) {
        ScaleDown();
    }

    if (info.num_samples > 1) {
        if (runtime->CanDownloadMsaa(info)) {
            const bool msaa_download_is_depth =
                (aspect_mask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
            const bool msaa_download_copies_stencil =
                msaa_download_is_depth && (aspect_mask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0 &&
                runtime->device.IsExtShaderStencilExportSupported();
            VkImageUsageFlags scratch_usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            if (msaa_download_is_depth) {
                scratch_usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
            } else {
                scratch_usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
            }
            const VkImageCreateInfo image_ci =
                MakeMsaaScratchImageCreateInfo(runtime->device, info, scratch_usage);
            const VkImage temp_vk_image = runtime->AcquireMsaaScratchImage(image_ci);

            const VkImageAspectFlags temp_aspect_mask = aspect_mask;
            const VkAccessFlags attachment_access =
                msaa_download_is_depth ? (VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                          VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)
                                       : (VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                          VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
            const VkPipelineStageFlags attachment_stage =
                msaa_download_is_depth ? (VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                          VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT)
                                       : VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;

            VideoCommon::Nx2Perf::BreakSite nx2_site{VideoCommon::Nx2Perf::Counter::SiteRbImageDownload};
            scheduler->RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Readback);
            scheduler->Record([temp_vk_image, temp_aspect_mask, attachment_access,
                               attachment_stage](vk::CommandBuffer cmdbuf) {
                const VkImageMemoryBarrier init_barrier{
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = 0,
                    .dstAccessMask = attachment_access,
                    .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                    .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = temp_vk_image,
                    .subresourceRange{
                        .aspectMask = temp_aspect_mask,
                        .baseMipLevel = 0,
                        .levelCount = VK_REMAINING_MIP_LEVELS,
                        .baseArrayLayer = 0,
                        .layerCount = VK_REMAINING_ARRAY_LAYERS,
                    },
                };
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, attachment_stage, 0,
                                       init_barrier);
            });

            boost::container::small_vector<VideoCommon::ImageCopy, 16> image_copies;
            image_copies.reserve(copies.size());
            for (const auto& copy : copies) {
                VideoCommon::ImageCopy image_copy;
                image_copy.src_offset = copy.image_offset;
                image_copy.dst_offset = copy.image_offset;
                image_copy.src_subresource = copy.image_subresource;
                image_copy.dst_subresource = copy.image_subresource;
                image_copy.extent = copy.image_extent;
                image_copies.push_back(image_copy);
            }

            if (msaa_download_is_depth) {
                runtime->blit_image_helper.CopyMSAADepth(
                    runtime->render_pass_cache, temp_vk_image, info.format, Handle(), info.format,
                    info.num_samples, {image_copies.data(), image_copies.size()},
                    msaa_download_copies_stencil, true);
            } else {
                runtime->blit_image_helper.CopyMSAA(runtime->render_pass_cache, temp_vk_image,
                                                    info.format, Handle(), info.format,
                                                    info.num_samples,
                                                    {image_copies.data(), image_copies.size()},
                                                    true);
            }

            boost::container::small_vector<VkBuffer, 8> buffers_vector{};
            boost::container::small_vector<boost::container::small_vector<VkBufferImageCopy, 16>, 8>
                vk_copies;
            for (size_t index = 0; index < buffers_span.size(); index++) {
                buffers_vector.emplace_back(buffers_span[index]);
                vk_copies.emplace_back(
                    TransformBufferImageCopies(copies, offsets_span[index], aspect_mask));
            }

            scheduler->RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Readback);
            scheduler->Record([buffers = std::move(buffers_vector), image = temp_vk_image,
                               aspect_mask_ = aspect_mask, vk_copies](vk::CommandBuffer cmdbuf) {
                const VkImageMemoryBarrier read_barrier{
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                    .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = image,
                    .subresourceRange{
                        .aspectMask = aspect_mask_,
                        .baseMipLevel = 0,
                        .levelCount = VK_REMAINING_MIP_LEVELS,
                        .baseArrayLayer = 0,
                        .layerCount = VK_REMAINING_ARRAY_LAYERS,
                    },
                };
                cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       0, read_barrier);

                for (size_t index = 0; index < buffers.size(); index++) {
                    cmdbuf.CopyImageToBuffer(image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffers[index],
                                             vk_copies[index]);
                }

                const VkMemoryBarrier memory_write_barrier{
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                };
                const VkImageMemoryBarrier image_write_barrier{
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = 0,
                    .dstAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = image,
                    .subresourceRange{
                        .aspectMask = aspect_mask_,
                        .baseMipLevel = 0,
                        .levelCount = VK_REMAINING_MIP_LEVELS,
                        .baseArrayLayer = 0,
                        .layerCount = VK_REMAINING_ARRAY_LAYERS,
                    },
                };
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, vk::PIPELINE_STAGE_GRAPHICS_COMPUTE,
                                       0, memory_write_barrier, nullptr, image_write_barrier);
            });
            runtime->ReleaseMsaaScratchImage(temp_vk_image);
        }
        if (is_rescaled) {
            ScaleUp(true);
        }
        return;
    } else {
        boost::container::small_vector<VkBuffer, 8> buffers_vector{};
        boost::container::small_vector<boost::container::small_vector<VkBufferImageCopy, 16>, 8>
            vk_copies;
        for (size_t index = 0; index < buffers_span.size(); index++) {
            buffers_vector.emplace_back(buffers_span[index]);
            vk_copies.emplace_back(
                TransformBufferImageCopies(copies, offsets_span[index], aspect_mask));
        }
        VideoCommon::Nx2Perf::BreakSite nx2_site{VideoCommon::Nx2Perf::Counter::SiteRbImageDownload};
        scheduler->RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Readback);
        scheduler->Record([buffers = std::move(buffers_vector), image = *original_image,
                           aspect_mask_ = aspect_mask, vk_copies](vk::CommandBuffer cmdbuf) {
            const VkImageMemoryBarrier read_barrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = image,
                .subresourceRange{
                    .aspectMask = aspect_mask_,
                    .baseMipLevel = 0,
                    .levelCount = VK_REMAINING_MIP_LEVELS,
                    .baseArrayLayer = 0,
                    .layerCount = VK_REMAINING_ARRAY_LAYERS,
                },
            };
            cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   0, read_barrier);

            for (size_t index = 0; index < buffers.size(); index++) {
                cmdbuf.CopyImageToBuffer(image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffers[index],
                                         vk_copies[index]);
            }

            const VkMemoryBarrier memory_write_barrier{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            };
            const VkImageMemoryBarrier image_write_barrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = 0,
                .dstAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = image,
                .subresourceRange{
                    .aspectMask = aspect_mask_,
                    .baseMipLevel = 0,
                    .levelCount = VK_REMAINING_MIP_LEVELS,
                    .baseArrayLayer = 0,
                    .layerCount = VK_REMAINING_ARRAY_LAYERS,
                },
            };
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, vk::PIPELINE_STAGE_GRAPHICS_COMPUTE,
                                   0, memory_write_barrier, nullptr, image_write_barrier);
        });
    }

    if (is_rescaled) {
        ScaleUp(true);
    }
}

void Image::DownloadMemory(const StagingBufferRef& map, std::span<const BufferImageCopy> copies) {
    std::array buffers{
        map.buffer,
    };
    std::array offsets{
        static_cast<size_t>(map.offset),
    };
    DownloadMemory(buffers, offsets, copies);
}

VkImageView Image::StorageImageView(s32 level) noexcept {
    auto& view = storage_image_views[level];
    if (!view) {
        auto format_info =
            MaxwellToVK::SurfaceFormat(runtime->device, FormatType::Optimal, true, info.format);
        if (WillUseAcceleratedAstcDecode(runtime->device, info)) {
            format_info.format = VK_FORMAT_A8B8G8R8_UNORM_PACK32;
        }
        view = MakeStorageView(runtime->device.GetLogical(), level, *(this->*current_image),
                               format_info.format);
    }
    return *view;
}

bool Image::InitSparseLayers() {
    const Device& device = runtime->device;
    const VkImage handle = *original_image;
    const auto requirements = device.GetLogical().GetImageSparseMemoryRequirements(handle);
    const auto it = std::ranges::find_if(requirements, [](const auto& r) {
        return (r.formatProperties.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) != 0;
    });
    if (it == requirements.end()) {
        return false;
    }
    SparseLayerMemory& s = sparse_layers;
    s.allocator = &runtime->memory_allocator;
    s.requirements = device.GetLogical().GetImageMemoryRequirements(handle);
    s.sparse = *it;
    u32 offset = host_level_offset;
    const ImageInfo host =
        ArrayTrimmed(*runtime, gpu_addr, info, TrimmedHostInfo(device, info, offset), offset);
    s.width = host.size.width;
    s.height = host.size.height;
    s.levels = static_cast<u32>(host.resources.levels);
    // Sparse block size in texels (drivers give it in texels or in compressed blocks).
    const bool huge_astc = IsHugeAstcArray(device, info);
    const u32 block_width = huge_astc ? 1 : VideoCore::Surface::DefaultBlockWidth(info.format);
    const u32 block_height = huge_astc ? 1 : VideoCore::Surface::DefaultBlockHeight(info.format);
    const u64 block_bytes = huge_astc ? 4 : VideoCore::Surface::BytesPerBlock(info.format);
    const VkExtent3D granularity = it->formatProperties.imageGranularity;
    s.tile_width = granularity.width;
    s.tile_height = granularity.height;
    const u64 tile = s.requirements.alignment;
    if (u64{granularity.width / block_width} * (granularity.height / block_height) * block_bytes !=
            tile &&
        u64{granularity.width} * granularity.height * block_bytes == tile) {
        s.tile_width *= block_width;
        s.tile_height *= block_height;
    }
    // A block that is not one sparse page of the image can't be bound by (upstream d514ee0665:
    // AMD reported 65549 x 339860304 for Mario Kart World's RGBA8 terrain arrays).
    if (s.tile_width < block_width || s.tile_height < block_height ||
        u64{s.tile_width / block_width} * (s.tile_height / block_height) * block_bytes != tile) {
        LOG_WARNING(Render_Vulkan,
                    "Sparse layered image {:#x}: driver block {}x{} is not a {} byte page; not "
                    "using sparse layers",
                    gpu_addr, granularity.width, granularity.height, tile);
        return false;
    }
    const u32 tail_lod = (std::min)(it->imageMipTailFirstLod, s.levels);
    VkDeviceSize bytes = 0;
    for (u32 level = 0; level < tail_lod; ++level) {
        const u32 width = (std::max)(s.width >> level, 1U);
        const u32 height = (std::max)(s.height >> level, 1U);
        bytes += u64{Common::DivCeil(width, s.tile_width)} * Common::DivCeil(height, s.tile_height) *
                 tile;
    }
    if (tail_lod < s.levels &&
        (it->formatProperties.flags & VK_SPARSE_IMAGE_FORMAT_SINGLE_MIPTAIL_BIT) == 0) {
        bytes += it->imageMipTailSize;
    }
    s.layer_bytes = Common::AlignUp(bytes, tile);
    s.layer_memory.assign(static_cast<size_t>(info.resources.layers), VK_NULL_HANDLE);
    LOG_INFO(Render_Vulkan,
             "Sparse layered image {:#x}: {}x{} {} levels {} layers, {} KiB a layer, block {}x{}, "
             "mip tail from level {} ({} bytes at {:#x}, stride {:#x}, flags {:#x})",
             gpu_addr, s.width, s.height, s.levels, info.resources.layers, s.layer_bytes >> 10,
             s.tile_width, s.tile_height, it->imageMipTailFirstLod, it->imageMipTailSize,
             it->imageMipTailOffset, it->imageMipTailStride,
             static_cast<u32>(it->formatProperties.flags));
    // (A single-layer texture the driver's answers keep from memory by tile gets its memory
    // by layer, all of it at its first upload, like an array without tiles.)
    InitSparseTiles();
    return true;
}

void Image::FreeSparseTiles(SparseTileMemory* tiles) noexcept {
    delete tiles;
}

void Image::InitSparseTiles() {
    const bool allowed = SparseTilesAllowed();
    SparseLayerMemory& s = sparse_layers;
    const u64 tile = s.requirements.alignment;
    const u32 tail_lod = (std::min)(s.sparse.imageMipTailFirstLod, s.levels);
    // By tile only with a mip tail per layer (the layer's own allocation) or, for a
    // single-layer texture (a pool), with none at all (a short mip chain: every
    // level is tiles), and with a guest layout whose byte ranges ImageRowRects turns into
    // rectangles (one layer is asked).
    ImageInfo one_layer = info;
    one_layer.resources.layers = 1;
    const std::array whole{std::pair<u64, u64>{0, info.layer_stride}};
    const bool has_tail = tail_lod < s.levels;
    if (!allowed || tail_lod == 0 || (!has_tail && info.resources.layers != 1) ||
        tail_lod > std::tuple_size_v<decltype(SparseTileMemory::level_x)> ||
        (s.sparse.formatProperties.flags & VK_SPARSE_IMAGE_FORMAT_SINGLE_MIPTAIL_BIT) != 0 ||
        (has_tail && s.sparse.imageMipTailSize == 0) ||
        VideoCommon::ImageRowRects(one_layer, whole).empty()) {
        return;
    }
    auto tiles = std::make_unique<SparseTileMemory>();
    SparseTileMemory& t = *tiles;
    u32 base = 0;
    for (u32 level = 0; level < tail_lod; ++level) {
        t.level_x[level] = Common::DivCeil((std::max)(s.width >> level, 1U), s.tile_width);
        t.level_y[level] = Common::DivCeil((std::max)(s.height >> level, 1U), s.tile_height);
        t.level_base[level] = base;
        base += t.level_x[level] * t.level_y[level];
    }
    const size_t layers = static_cast<size_t>(info.resources.layers);
    t.tail_lod = tail_lod;
    t.layer_tiles = base;
    t.slot.assign(layers * base, 0);
    t.layer_bound.assign(layers, 0);
    t.slabs.allocator = s.allocator;
    t.aliased = s.allocator->SparseAliasing();
    s.tiles = tiles.release();
    LOG_INFO(Render_Vulkan, "Sparse layered image {:#x}: memory by tile, {} tiles of {} KiB a "
                            "layer {}",
             gpu_addr, base, tile >> 10, has_tail ? "below the mip tail" : "(no mip tail)");
}

bool Image::SparseLayerWhole(u32 layer) const noexcept {
    const SparseTileMemory* const t = sparse_layers.tiles;
    if (t == nullptr) {
        return SparseLayerBound(layer);
    }
    return layer < t->layer_bound.size() && t->layer_bound[layer] == t->layer_tiles;
}

u64 Image::SparseTileLayers() const noexcept {
    u64 layers = 0;
    for (u32 layer = 0; layer < sparse_layers.layer_memory.size(); ++layer) {
        layers += SparseLayerBound(layer) ? 1 : 0;
    }
    return layers;
}

std::vector<std::pair<u64, u64>>& Image::TileDirtyRanges() noexcept {
    return sparse_layers.tiles->dirty;
}

u64& Image::SparseHeldDue() noexcept {
    return sparse_layers.tiles->held_due;
}

u64 Image::SparseUnmappedBytes() const noexcept {
    return sparse_layers.tiles != nullptr
               ? sparse_layers.tiles->unmapped_tiles * sparse_layers.requirements.alignment
               : 0;
}

std::pair<u32, u32> Image::TakeTileSlots(u32 count) {
    using Slab = SparseTileMemory::Slab;
    constexpr u32 SlabTiles = SparseTileMemory::SlabTiles;
    SparseTileMemory& t = *sparse_layers.tiles;
    const auto is_used = [](const Slab& slab, u32 index) {
        return ((slab.used[index / 64] >> (index % 64)) & 1) != 0;
    };
    const auto take = [&](size_t slab_index, u32 first, u32 length) {
        Slab& slab = t.slabs.list[slab_index];
        for (u32 index = first; index < first + length; ++index) {
            slab.used[index / 64] |= u64{1} << (index % 64);
        }
        slab.used_count += length;
        return std::pair{static_cast<u32>(slab_index * SlabTiles + first), length};
    };
    count = (std::min)(count, SlabTiles);
    size_t empty_index = t.slabs.list.size();
    for (size_t slab_index = 0; slab_index < t.slabs.list.size(); ++slab_index) {
        const Slab& slab = t.slabs.list[slab_index];
        if (slab.allocation == VK_NULL_HANDLE) {
            empty_index = (std::min)(empty_index, slab_index);
            continue;
        }
        if (slab.used_count == SlabTiles) {
            continue;
        }
        u32 first = 0;
        while (is_used(slab, first)) {
            ++first;
        }
        u32 length = 1;
        while (length < count && first + length < SlabTiles && !is_used(slab, first + length)) {
            ++length;
        }
        return take(slab_index, first, length);
    }
    const u64 tile = sparse_layers.requirements.alignment;
    const VkMemoryRequirements requirements{
        .size = u64{SlabTiles} * tile,
        .alignment = tile,
        .memoryTypeBits = sparse_layers.requirements.memoryTypeBits,
    };
    Slab slab;
    slab.allocation =
        sparse_layers.allocator->AllocateSparseSlab(requirements, slab.memory, slab.offset);
    if (slab.allocation == VK_NULL_HANDLE) {
        return {0, 0};
    }
    if (empty_index == t.slabs.list.size()) {
        t.slabs.list.emplace_back();
    }
    t.slabs.list[empty_index] = slab;
    return take(empty_index, 0, count);
}

void Image::FreeTileSlots(u32 first, u32 count) {
    // The unbind is recorded in this tick: the slots stay taken until the GPU has finished it
    // (SettleTileSlots), so no later bind hands their memory to another tile before then.
    auto& freed = sparse_layers.tiles->freed;
    const u64 tick = scheduler->CurrentTick();
    constexpr u32 SlabTiles = SparseTileMemory::SlabTiles;
    if (!freed.empty() && freed.back().tick == tick &&
        freed.back().first + freed.back().count == first &&
        freed.back().first / SlabTiles == first / SlabTiles) {
        freed.back().count += count; // (a run of slots in one slab)
        return;
    }
    freed.push_back({tick, first, count});
}

u32 Image::ReleaseTileSlot(u32 slot) {
    SparseTileMemory& t = *sparse_layers.tiles;
    --t.bound_tiles;
    if (t.aliased) {
        if (--t.slot_refs[slot] != 0) {
            return 0;
        }
        if (t.slot_key[slot] != 0) {
            t.by_key.erase(t.slot_key[slot]);
            t.slot_key[slot] = 0;
        }
    }
    --t.used_slots;
    FreeTileSlots(slot, 1);
    return 1;
}

bool Image::HoldRemap(size_t index) {
    SparseTileMemory& t = *sparse_layers.tiles;
    if (t.remap_tick.empty()) {
        t.remap_tick.assign(t.slot.size(), 0);
    }
    // remap_tick is the last tick in which the tile was held, so the last one whose draws can
    // have used the old mapping (while tiles are held, every use of the image comes through
    // HoldTileRemaps). The tile moves when the GPU has finished that tick and nothing recorded
    // before in the current one used the image; else it is held in this tick too.
    const u64 now = scheduler->CurrentTick();
    const u64 last = t.remap_tick[index];
    if (last != 0 && last != now && t.refresh_first && scheduler->IsFreeRecorded(last)) {
        return false;
    }
    t.remap_tick[index] = now;
    return true;
}

bool Image::SparseRemapsHeld() const noexcept {
    return sparse_layers.tiles != nullptr && sparse_layers.tiles->aliased &&
           sparse_layers.tiles->held_tick == scheduler->CurrentTick();
}

std::vector<VideoCommon::ImageRect> Image::HoldTileRemaps(
    std::span<const VideoCommon::ImageRect> rects, const TileKey& key) {
    SparseTileMemory& t = *sparse_layers.tiles;
    const SparseLayerMemory& s = sparse_layers;
    const u64 now = scheduler->CurrentTick();
    t.refresh_first = t.refresh_tick != now;
    t.refresh_tick = now;
    // Tiles held in tick after tick while the GPU stays behind (the image is used in every
    // tick, so the last tick it was held in is never finished at the next one's start) are not
    // left waiting for ever: after RemapStallTicks the last hold's tick is waited for.
    constexpr u32 RemapStallTicks = 4;
    if (t.refresh_first && t.held_tick != 0 && t.remap_stalls >= RemapStallTicks) {
        const u64 recorded = scheduler->RecordedTick(t.held_tick);
        // A cancelled wait leaves the stall count and holds intact. HoldRemap
        // still checks the real tick before changing any individual mapping.
        if (recorded < now && scheduler->Wait(recorded)) {
            t.remap_stalls = 0;
        }
    }
    std::vector<VideoCommon::ImageRect> held;
    for (const VideoCommon::ImageRect& rect : rects) {
        const u32 layer = static_cast<u32>(rect.layer);
        const u32 level = static_cast<u32>(rect.level);
        if (layer >= t.layer_bound.size() || level >= t.tail_lod) {
            continue;
        }
        const u32 x0 = rect.x / s.tile_width;
        const u32 x1 = (std::min)(Common::DivCeil(rect.x + rect.width, s.tile_width),
                                  t.level_x[level]);
        const u32 y0 = rect.y / s.tile_height;
        const u32 y1 = (std::min)(Common::DivCeil(rect.y + rect.height, s.tile_height),
                                  t.level_y[level]);
        for (u32 y = y0; y < y1; ++y) {
            const size_t row = size_t{layer} * t.layer_tiles + t.level_base[level] +
                               size_t{y} * t.level_x[level];
            for (u32 x = x0; x < x1; ++x) {
                const u32 cell = t.slot[row + x];
                if (cell == 0) {
                    continue;
                }
                const u32 slot = (cell & SparseTileMemory::SlotMask) - 1;
                const u64 wanted = key(layer, level, x, y);
                if (t.slot_key[slot] == wanted && (wanted != 0 || t.slot_refs[slot] == 1)) {
                    continue;
                }
                if (!HoldRemap(row + x)) {
                    continue;
                }
                held.push_back({
                    .level = static_cast<s32>(level),
                    .layer = static_cast<s32>(layer),
                    .x = x * s.tile_width,
                    .y = y * s.tile_height,
                    .width = s.tile_width,
                    .height = s.tile_height,
                });
            }
        }
    }
    if (!held.empty()) {
        t.remap_stalls += t.refresh_first ? 1 : 0;
        t.held_tick = now;
    } else {
        t.remap_stalls = 0;
    }
    return held;
}

bool Image::SparseAliased() const noexcept {
    return sparse_layers.tiles != nullptr && sparse_layers.tiles->aliased;
}

std::pair<u64, bool> Image::SparseTileSlotKey(u32 layer, u32 level, u32 x, u32 y) const noexcept {
    const SparseTileMemory& t = *sparse_layers.tiles;
    if (layer >= t.layer_bound.size() || level >= t.tail_lod || x >= t.level_x[level] ||
        y >= t.level_y[level]) {
        return {0, false};
    }
    const u32 cell = t.slot[size_t{layer} * t.layer_tiles + t.level_base[level] +
                            size_t{y} * t.level_x[level] + x];
    if (cell == 0) {
        return {0, false};
    }
    const u32 slot = (cell & SparseTileMemory::SlotMask) - 1;
    return {slot < t.slot_key.size() ? t.slot_key[slot] : 0, true};
}

u64 Image::SparseAliasSavedBytes() const noexcept {
    const SparseTileMemory& t = *sparse_layers.tiles;
    return (t.bound_tiles - t.used_slots) * sparse_layers.requirements.alignment;
}

std::vector<std::array<u32, 4>> Image::SparseSharedPairs(size_t max) const {
    // Tiles of host level 0 that are on one slot with a tile of another layer.
    std::vector<std::array<u32, 4>> pairs;
    const SparseTileMemory& t = *sparse_layers.tiles;
    if (!t.aliased || t.tail_lod == 0) {
        return pairs;
    }
    const u32 layers = static_cast<u32>(t.layer_bound.size());
    const size_t level_tiles = size_t{t.level_x[0]} * t.level_y[0];
    std::unordered_map<u32, u32> first_layer; // slot -> the first layer seen on it
    // (Spread over the level: every 37th tile.)
    for (size_t tile = 0; tile < level_tiles && pairs.size() < max; tile += 37) {
        first_layer.clear();
        for (u32 layer = 0; layer < layers && pairs.size() < max; ++layer) {
            const u32 cell = t.slot[size_t{layer} * t.layer_tiles + t.level_base[0] + tile];
            if (cell == 0 || (cell & SparseTileMemory::Unmapped) != 0) {
                continue;
            }
            const u32 slot = (cell & SparseTileMemory::SlotMask) - 1;
            if (slot >= t.slot_refs.size() || t.slot_refs[slot] < 2) {
                continue;
            }
            const auto [it, is_new] = first_layer.try_emplace(slot, layer);
            if (!is_new) {
                pairs.push_back({it->second, layer, static_cast<u32>(tile % t.level_x[0]),
                                 static_cast<u32>(tile / t.level_x[0])});
                break;
            }
        }
    }
    return pairs;
}

std::pair<u64, u64> Image::SparseTileCounts() const noexcept {
    return {sparse_layers.tiles->bound_tiles, sparse_layers.tiles->used_slots};
}

bool Image::BindTilesAliased(std::span<const VideoCommon::ImageRect> rects, const TileKey& key,
                             u64* new_bytes, std::vector<VideoCommon::ImageRect>* left) {
    SettleTileSlots();
    SparseTileMemory& t = *sparse_layers.tiles;
    SparseLayerMemory& s = sparse_layers;
    const u64 tile = s.requirements.alignment;
    std::vector<VkSparseImageMemoryBind> image_binds;
    std::vector<VkSparseMemoryBind> opaque_binds;
    bool complete = true;
    bool no_slots = false; // the allocator has no memory for a new slot
    u32 last_slot = 0; // of the last bind pushed, for runs
    const auto bind_tail = [&](u32 layer) {
        // (Or the image has no mip tail. Joined bitwise: the bind's control flow is profiled.)
        if (static_cast<bool>((s.layer_memory[layer] != VK_NULL_HANDLE) |
                              (t.tail_lod >= s.levels))) {
            return true;
        }
        const VkMemoryRequirements requirements{
            .size = Common::AlignUp(s.sparse.imageMipTailSize, tile),
            .alignment = tile,
            .memoryTypeBits = s.requirements.memoryTypeBits,
        };
        VkSparseMemoryBind bind{
            .resourceOffset = s.sparse.imageMipTailOffset + layer * s.sparse.imageMipTailStride,
            .size = s.sparse.imageMipTailSize,
            .memory = VK_NULL_HANDLE,
            .memoryOffset = 0,
            .flags = 0,
        };
        const VmaAllocation allocation =
            s.allocator->AllocateSparseMemory(requirements, bind.memory, bind.memoryOffset);
        if (allocation == VK_NULL_HANDLE) {
            return false;
        }
        s.layer_memory[layer] = allocation;
        s.bound_bytes += requirements.size;
        opaque_binds.push_back(bind);
        return true;
    };
    for (const VideoCommon::ImageRect& rect : rects) {
        const u32 layer = static_cast<u32>(rect.layer);
        const u32 level = static_cast<u32>(rect.level);
        if (layer >= t.layer_bound.size() || level >= s.levels) {
            continue;
        }
        // Out of memory does not end the pass: the uploads that follow go to every tile under
        // `rects`, so each tile has to end on the slot of what it shows now, or without one. A
        // tile left on the slot of other memory would get this upload into texels other tiles
        // show.
        if (!bind_tail(layer)) {
            complete = false; // (the layer's tail reads zero; its tiles are still seen to)
        }
        if (level >= t.tail_lod) {
            continue; // in the tail (a layer's own, never shared)
        }
        const u32 level_width = (std::max)(s.width >> level, 1U);
        const u32 level_height = (std::max)(s.height >> level, 1U);
        const u32 x0 = rect.x / s.tile_width;
        const u32 x1 = (std::min)(Common::DivCeil(rect.x + rect.width, s.tile_width),
                                  t.level_x[level]);
        const u32 y0 = rect.y / s.tile_height;
        const u32 y1 = (std::min)(Common::DivCeil(rect.y + rect.height, s.tile_height),
                                  t.level_y[level]);
        for (u32 y = y0; y < y1; ++y) {
            u32* const row = t.slot.data() + size_t{layer} * t.layer_tiles + t.level_base[level] +
                             size_t{y} * t.level_x[level];
            for (u32 x = x0; x < x1; ++x) {
                const u64 wanted = key(layer, level, x, y);
                if (row[x] != 0) {
                    if ((row[x] & SparseTileMemory::Unmapped) != 0) {
                        t.unmapped_new -= (row[x] & SparseTileMemory::UnmappedNew) != 0 ? 1 : 0;
                        row[x] &= SparseTileMemory::SlotMask; // mapped again, uploaded next
                        --t.unmapped_tiles;
                    }
                    const u32 held = row[x] - 1;
                    const size_t index = static_cast<size_t>(row - t.slot.data()) + x;
                    if (t.slot_key[held] == wanted && (wanted != 0 || t.slot_refs[held] == 1)) {
                        if (!t.remap_tick.empty()) {
                            t.remap_tick[index] = 0;
                        }
                        continue; // the same memory as before
                    }
                    if (HoldRemap(index)) {
                        if (left != nullptr) {
                            left->push_back({
                                .level = static_cast<s32>(level),
                                .layer = static_cast<s32>(layer),
                                .x = x * s.tile_width,
                                .y = y * s.tile_height,
                                .width = 1,
                                .height = 1,
                            });
                        }
                        continue; // (HoldTileRemaps: it stays where it is for now)
                    }
                    t.remap_tick[index] = 0;
                }
                if (left != nullptr && (wanted == 0 || !t.by_key.contains(wanted))) {
                    left->push_back({
                        .level = static_cast<s32>(level),
                        .layer = static_cast<s32>(layer),
                        .x = x * s.tile_width,
                        .y = y * s.tile_height,
                        .width = 1,
                        .height = 1,
                    });
                    continue; // (no slot with texels to take)
                }
                // The slot for what the tile shows now: its key's, or a new one. Taken before
                // a slot the tile held for other memory is left.
                u32 slot = 0;
                bool have = true;
                bool fresh = false;
                const auto shared = wanted != 0 ? t.by_key.find(wanted) : t.by_key.end();
                if (shared != t.by_key.end()) {
                    slot = shared->second;
                } else if (no_slots) {
                    have = false; // (not asked again once the allocator has refused)
                } else {
                    const auto [first, count] = TakeTileSlots(1);
                    have = count != 0;
                    fresh = have;
                    slot = first;
                    no_slots = !have;
                }
                if (row[x] != 0) {
                    // The game shows other memory here now: the tile leaves its slot. Without a
                    // new one (out of memory) it is unbound outright: left on the old slot, the
                    // upload that follows would write this tile's texels into memory other
                    // tiles show, and the slot could be freed while still mapped here.
                    s.bound_bytes -= ReleaseTileSlot(row[x] - 1) * tile;
                    row[x] = 0;
                    --t.layer_bound[layer];
                    if (!have) {
                        image_binds.push_back(VkSparseImageMemoryBind{
                            .subresource{
                                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                                .mipLevel = level,
                                .arrayLayer = layer,
                            },
                            .offset{static_cast<s32>(x * s.tile_width),
                                    static_cast<s32>(y * s.tile_height), 0},
                            .extent{(std::min)(s.tile_width, level_width - x * s.tile_width),
                                    (std::min)(s.tile_height, level_height - y * s.tile_height),
                                    1},
                            .memory = VK_NULL_HANDLE,
                            .memoryOffset = 0,
                            .flags = 0,
                        });
                        last_slot = ~0U - 1; // (no run goes on from an unbind)
                    }
                }
                if (!have) {
                    complete = false;
                    continue; // (no slot for this tile; the next may have its key's)
                }
                if (!fresh) {
                    ++t.slot_refs[slot];
                } else {
                    const size_t slots = t.slabs.list.size() * SparseTileMemory::SlabTiles;
                    if (t.slot_refs.size() < slots) {
                        t.slot_refs.resize(slots, 0);
                        t.slot_key.resize(slots, 0);
                    }
                    t.slot_refs[slot] = 1;
                    t.slot_key[slot] = wanted;
                    if (wanted != 0) {
                        t.by_key.emplace(wanted, slot);
                    }
                    ++t.used_slots;
                    s.bound_bytes += tile;
                    if (new_bytes != nullptr) {
                        *new_bytes += tile;
                    }
                }
                row[x] = slot + 1;
                ++t.bound_tiles;
                ++t.layer_bound[layer];
                const SparseTileMemory::Slab& slab =
                    t.slabs.list[slot / SparseTileMemory::SlabTiles];
                // A run: the tile to the right of the last bind's, on the next slot of its slab.
                if (!image_binds.empty() && slot == last_slot + 1 &&
                    slot % SparseTileMemory::SlabTiles != 0) {
                    VkSparseImageMemoryBind& last = image_binds.back();
                    if (last.subresource.mipLevel == level &&
                        last.subresource.arrayLayer == layer &&
                        last.offset.y == static_cast<s32>(y * s.tile_height) &&
                        last.offset.x + static_cast<s32>(last.extent.width) ==
                            static_cast<s32>(x * s.tile_width)) {
                        last.extent.width = (std::min)(last.extent.width + s.tile_width,
                                                       level_width - last.offset.x);
                        last_slot = slot;
                        continue;
                    }
                }
                image_binds.push_back(VkSparseImageMemoryBind{
                    .subresource{
                        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                        .mipLevel = level,
                        .arrayLayer = layer,
                    },
                    .offset{static_cast<s32>(x * s.tile_width),
                            static_cast<s32>(y * s.tile_height), 0},
                    .extent{(std::min)(s.tile_width, level_width - x * s.tile_width),
                            (std::min)(s.tile_height, level_height - y * s.tile_height), 1},
                    .memory = slab.memory,
                    .memoryOffset = slab.offset + u64{slot % SparseTileMemory::SlabTiles} * tile,
                    .flags = 0,
                });
                last_slot = slot;
            }
        }
    }
    if (!complete) {
        VideoCommon::Nx2Diag::Note(VideoCommon::Nx2Diag::Counter::SparseOom, [&] {
            return fmt::format("sparse image {:#x}: tiles not backed (out of device memory)",
                               gpu_addr);
        });
    }
    RecordSparseBinds(std::move(image_binds), std::move(opaque_binds));
    return complete;
}

bool Image::SettleTileSlots() {
    if (!sparse_layers.tiles) {
        return false;
    }
    constexpr u32 SlabTiles = SparseTileMemory::SlabTiles;
    SparseTileMemory& t = *sparse_layers.tiles;
    if (t.freed.empty() || Common::HostFault::GpuUnfinished()) {
        return !t.freed.empty();
    }
    std::erase_if(t.freed, [&](const SparseTileMemory::Freed& freed) {
        if (!scheduler->IsFreeRecorded(freed.tick)) {
            return false;
        }
        SparseTileMemory::Slab& slab = t.slabs.list[freed.first / SlabTiles];
        for (u32 index = freed.first % SlabTiles; index < freed.first % SlabTiles + freed.count;
             ++index) {
            slab.used[index / 64] &= ~(u64{1} << (index % 64));
        }
        slab.used_count -= freed.count;
        if (slab.used_count == 0) {
            // (Its unbind has run and the GPU is done with it: freed at the next frame tick.)
            runtime->RetireSparseMemory(freed.tick, slab.allocation);
            slab = {};
        }
        return true;
    });
    return !t.freed.empty();
}

void Image::RecordSparseBinds(std::vector<VkSparseImageMemoryBind> image_binds,
                              std::vector<VkSparseMemoryBind> opaque_binds) {
    if (image_binds.empty() && opaque_binds.empty()) {
        return;
    }
    ++runtime->sparse_bind_stats.bind_calls;
    Common::MemCensus::Add(Common::MemCensus::Gauge::SparseBinds, 1);
    // In command order on the submit thread: after the command buffers submitted so far, before
    // the one being recorded (whose uploads fill the tiles) is submitted. The queue keeps that
    // order, so nothing waits for a fence.
    scheduler->RecordNoAccess([queue = runtime->device.GetGraphicsQueue(), sched = scheduler,
                               image = *original_image, address = gpu_addr,
                               image_binds = std::move(image_binds),
                               opaque_binds = std::move(opaque_binds)](vk::CommandBuffer) {
        const VkSparseImageMemoryBindInfo image_bind_info{
            .image = image,
            .bindCount = static_cast<u32>(image_binds.size()),
            .pBinds = image_binds.data(),
        };
        const VkSparseImageOpaqueMemoryBindInfo opaque_bind_info{
            .image = image,
            .bindCount = static_cast<u32>(opaque_binds.size()),
            .pBinds = opaque_binds.data(),
        };
        const VkBindSparseInfo bind_info{
            .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
            .pNext = nullptr,
            .waitSemaphoreCount = 0,
            .pWaitSemaphores = nullptr,
            .bufferBindCount = 0,
            .pBufferBinds = nullptr,
            .imageOpaqueBindCount = opaque_binds.empty() ? 0U : 1U,
            .pImageOpaqueBinds = opaque_binds.empty() ? nullptr : &opaque_bind_info,
            .imageBindCount = image_binds.empty() ? 0U : 1U,
            .pImageBinds = image_binds.empty() ? nullptr : &image_bind_info,
            .signalSemaphoreCount = 0,
            .pSignalSemaphores = nullptr,
        };
        namespace MC = Common::MemCensus;
        const u64 ops = image_binds.size() + opaque_binds.size();
        const auto start = std::chrono::steady_clock::now();
        VkResult result;
        {
            std::scoped_lock lock{sched->submit_mutex};
            result = queue.BindSparse(bind_info);
        }
        const u64 ns = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                            std::chrono::steady_clock::now() - start)
                                            .count());
        // (This thread is the only writer of the two maxima.)
        MC::Add(MC::Gauge::SparseBindOps, ops);
        MC::Add(MC::Gauge::SparseBindNs, ns);
        if (ops > MC::Get(MC::Gauge::SparseBindMaxOps)) {
            MC::Set(MC::Gauge::SparseBindMaxOps, ops);
        }
        if (ns > MC::Get(MC::Gauge::SparseBindMaxNs)) {
            MC::Set(MC::Gauge::SparseBindMaxNs, ns);
        }
        if (result != VK_SUCCESS) {
            // The tile state already counts on these binds: no way back, the session ends.
            LOG_ERROR(Render_Vulkan, "Sparse image {:#x}: binding {} tile runs failed ({})",
                      address, ops, static_cast<int>(result));
            using Kind = Common::HostFault::Kind;
            const Kind kind = result == VK_ERROR_DEVICE_LOST ? Kind::DeviceLost
                              : result == VK_ERROR_OUT_OF_DEVICE_MEMORY ||
                                      result == VK_ERROR_OUT_OF_HOST_MEMORY
                                    ? Kind::OutOfMemory
                                    : Kind::DriverError;
            Common::HostFault::Report(
                kind, fmt::format("vkQueueBindSparse: {}", vk::Exception(result).what()));
        }
    });
}

bool Image::BindTiles(std::span<const VideoCommon::ImageRect> rects) {
    SettleTileSlots();
    SparseTileMemory& t = *sparse_layers.tiles;
    SparseLayerMemory& s = sparse_layers;
    const u64 tile = s.requirements.alignment;
    std::vector<VkSparseImageMemoryBind> image_binds;
    std::vector<VkSparseMemoryBind> opaque_binds;
    bool complete = true;
    const auto slot_memory = [&](u32 slot, VkDeviceMemory& memory, VkDeviceSize& offset) {
        const SparseTileMemory::Slab& slab = t.slabs.list[slot / SparseTileMemory::SlabTiles];
        memory = slab.memory;
        offset = slab.offset + u64{slot % SparseTileMemory::SlabTiles} * tile;
    };
    const auto out_of_memory = [&] {
        complete = false;
        VideoCommon::Nx2Diag::Note(VideoCommon::Nx2Diag::Counter::SparseOom, [&] {
            return fmt::format("sparse image {:#x}: tiles not backed (out of device memory)",
                               gpu_addr);
        });
        // (The caller decides: TextureCache::NoteTileOutOfMemory collects, tries again, and
        // ends the session cleanly when that does not help.)
    };
    // A layer's mip tail gets memory (an allocation of its own) with the layer's first tile.
    const auto bind_tail = [&](u32 layer) {
        // (Or the image has no mip tail. Joined bitwise: the bind's control flow is profiled.)
        if (static_cast<bool>((s.layer_memory[layer] != VK_NULL_HANDLE) |
                              (t.tail_lod >= s.levels))) {
            return true;
        }
        const VkMemoryRequirements requirements{
            .size = Common::AlignUp(s.sparse.imageMipTailSize, tile),
            .alignment = tile,
            .memoryTypeBits = s.requirements.memoryTypeBits,
        };
        VkSparseMemoryBind bind{
            .resourceOffset = s.sparse.imageMipTailOffset + layer * s.sparse.imageMipTailStride,
            .size = s.sparse.imageMipTailSize,
            .memory = VK_NULL_HANDLE,
            .memoryOffset = 0,
            .flags = 0,
        };
        const VmaAllocation allocation =
            s.allocator->AllocateSparseMemory(requirements, bind.memory, bind.memoryOffset);
        if (allocation == VK_NULL_HANDLE) {
            return false;
        }
        s.layer_memory[layer] = allocation;
        s.bound_bytes += requirements.size;
        opaque_binds.push_back(bind);
        return true;
    };
    for (const VideoCommon::ImageRect& rect : rects) {
        const u32 layer = static_cast<u32>(rect.layer);
        const u32 level = static_cast<u32>(rect.level);
        if (!complete || layer >= t.layer_bound.size() || level >= s.levels) {
            continue;
        }
        if (!bind_tail(layer)) {
            out_of_memory();
            break;
        }
        if (level >= t.tail_lod) {
            continue; // in the tail
        }
        const u32 level_width = (std::max)(s.width >> level, 1U);
        const u32 level_height = (std::max)(s.height >> level, 1U);
        const u32 x0 = rect.x / s.tile_width;
        const u32 x1 = (std::min)(Common::DivCeil(rect.x + rect.width, s.tile_width),
                                  t.level_x[level]);
        const u32 y0 = rect.y / s.tile_height;
        const u32 y1 = (std::min)(Common::DivCeil(rect.y + rect.height, s.tile_height),
                                  t.level_y[level]);
        for (u32 y = y0; y < y1 && complete; ++y) {
            u32* const row = t.slot.data() + size_t{layer} * t.layer_tiles + t.level_base[level] +
                             size_t{y} * t.level_x[level];
            for (u32 x = x0; x < x1;) {
                if (row[x] != 0) {
                    if ((row[x] & SparseTileMemory::Unmapped) != 0) {
                        t.unmapped_new -= (row[x] & SparseTileMemory::UnmappedNew) != 0 ? 1 : 0;
                        row[x] &= SparseTileMemory::SlotMask; // mapped again, uploaded next
                        --t.unmapped_tiles;
                    }
                    const size_t index = static_cast<size_t>(row - t.slot.data()) + x;
                    if (!t.aliased || t.remap_tick.empty() || t.remap_tick[index] == 0) {
                        ++x;
                        continue;
                    }
                    // A tile that waits for the slot of other memory (HoldTileRemaps) is still
                    // on its old slot, whose texels other tiles show. What this bind is for
                    // (a GPU copy into the layer, a whole-layer upload) must not reach them:
                    // the tile gets a slot of its own now, or none. Work of an earlier tick
                    // may still read it through the old slot, and the bind is not ordered
                    // after that: waited for where it is submitted. (What was recorded before
                    // in the current tick reads the new slot; it cannot be submitted here.)
                    if (const u64 used = scheduler->RecordedTick(t.remap_tick[index]);
                        used < scheduler->CurrentTick()) {
                        if (!scheduler->Wait(used)) [[unlikely]] {
                            return false; // keep the old slot and its remap tick
                        }
                    }
                    Common::MemCensus::Add(Common::MemCensus::Gauge::TileHeldMoves, 1);
                    t.remap_tick[index] = 0;
                    const auto [own, got] = TakeTileSlots(1);
                    s.bound_bytes -= ReleaseTileSlot(row[x] - 1) * tile;
                    row[x] = 0;
                    --t.layer_bound[layer];
                    VkSparseImageMemoryBind move{
                        .subresource{
                            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                            .mipLevel = level,
                            .arrayLayer = layer,
                        },
                        .offset{static_cast<s32>(x * s.tile_width),
                                static_cast<s32>(y * s.tile_height), 0},
                        .extent{(std::min)(s.tile_width, level_width - x * s.tile_width),
                                (std::min)(s.tile_height, level_height - y * s.tile_height), 1},
                        .memory = VK_NULL_HANDLE,
                        .memoryOffset = 0,
                        .flags = 0,
                    };
                    if (got != 0) {
                        const size_t slots = t.slabs.list.size() * SparseTileMemory::SlabTiles;
                        if (t.slot_refs.size() < slots) {
                            t.slot_refs.resize(slots, 0);
                            t.slot_key.resize(slots, 0);
                        }
                        t.slot_refs[own] = 1;
                        t.slot_key[own] = 0;
                        slot_memory(own, move.memory, move.memoryOffset);
                        row[x] = own + 1;
                        ++t.bound_tiles;
                        ++t.used_slots;
                        ++t.layer_bound[layer];
                        s.bound_bytes += tile;
                    } else {
                        out_of_memory();
                    }
                    image_binds.push_back(move);
                    ++x;
                    continue;
                }
                u32 end = x + 1;
                while (end < x1 && row[end] == 0) {
                    ++end;
                }
                const auto [first, count] = TakeTileSlots(end - x);
                if (count == 0) {
                    out_of_memory();
                    break;
                }
                VkSparseImageMemoryBind bind{
                    .subresource{
                        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                        .mipLevel = level,
                        .arrayLayer = layer,
                    },
                    .offset{static_cast<s32>(x * s.tile_width),
                            static_cast<s32>(y * s.tile_height), 0},
                    .extent{(std::min)(count * s.tile_width, level_width - x * s.tile_width),
                            (std::min)(s.tile_height, level_height - y * s.tile_height), 1},
                    .memory = VK_NULL_HANDLE,
                    .memoryOffset = 0,
                    .flags = 0,
                };
                slot_memory(first, bind.memory, bind.memoryOffset);
                image_binds.push_back(bind);
                for (u32 index = 0; index < count; ++index) {
                    row[x + index] = first + index + 1;
                }
                if (t.aliased) {
                    // On an image whose tiles share memory (this is the whole-layer bind for a
                    // GPU write, BindLayerTiles): slots of their own, counted like the others.
                    // Tiles that are on a shared slot already stay there, so the write shows
                    // through every tile on it, as it does in the game's memory.
                    const size_t slots = t.slabs.list.size() * SparseTileMemory::SlabTiles;
                    if (t.slot_refs.size() < slots) {
                        t.slot_refs.resize(slots, 0);
                        t.slot_key.resize(slots, 0);
                    }
                    for (u32 index = 0; index < count; ++index) {
                        t.slot_refs[first + index] = 1;
                        t.slot_key[first + index] = 0;
                    }
                }
                t.bound_tiles += count;
                t.used_slots += count;
                s.bound_bytes += count * tile;
                t.layer_bound[layer] += count;
                x += count;
            }
        }
    }
    RecordSparseBinds(std::move(image_binds), std::move(opaque_binds));
    return complete;
}

std::vector<u32> Image::BindLayerTiles(std::span<const u32> layers) {
    const SparseTileMemory& t = *sparse_layers.tiles;
    const SparseLayerMemory& s = sparse_layers;
    std::vector<VideoCommon::ImageRect> rects;
    for (const u32 layer : layers) {
        for (u32 level = 0; level < t.tail_lod; ++level) {
            rects.push_back({
                .level = static_cast<s32>(level),
                .layer = static_cast<s32>(layer),
                .x = 0,
                .y = 0,
                .width = (std::max)(s.width >> level, 1U),
                .height = (std::max)(s.height >> level, 1U),
            });
        }
    }
    BindTiles(rects);
    std::vector<u32> bound;
    for (const u32 layer : layers) {
        if (SparseLayerWhole(layer)) {
            bound.push_back(layer);
        }
    }
    return bound;
}

void Image::MarkTilesUnmapped(std::span<const VideoCommon::ImageRect> rects) {
    SparseTileMemory& t = *sparse_layers.tiles;
    const SparseLayerMemory& s = sparse_layers;
    // Into the older batch while it is empty or of this tick, else into the newer one.
    const u64 tick = scheduler->CurrentTick();
    const bool newer = t.unmapped_tiles != t.unmapped_new && tick != t.unmapped_tick;
    const u32 flags =
        SparseTileMemory::Unmapped | (newer ? SparseTileMemory::UnmappedNew : u32{0});
    for (const VideoCommon::ImageRect& rect : rects) {
        const u32 layer = static_cast<u32>(rect.layer);
        const u32 level = static_cast<u32>(rect.level);
        if (layer >= t.layer_bound.size() || level >= t.tail_lod) {
            continue;
        }
        // The tiles wholly inside the rectangle (one that reaches the level's edge ends there).
        const u32 level_width = (std::max)(s.width >> level, 1U);
        const u32 level_height = (std::max)(s.height >> level, 1U);
        const u32 x0 = Common::DivCeil(rect.x, s.tile_width);
        const u32 x1 = rect.x + rect.width >= level_width ? t.level_x[level]
                                                          : (rect.x + rect.width) / s.tile_width;
        const u32 y0 = Common::DivCeil(rect.y, s.tile_height);
        const u32 y1 = rect.y + rect.height >= level_height
                           ? t.level_y[level]
                           : (rect.y + rect.height) / s.tile_height;
        for (u32 y = y0; y < y1; ++y) {
            u32* const row = t.slot.data() + size_t{layer} * t.layer_tiles + t.level_base[level] +
                             size_t{y} * t.level_x[level];
            for (u32 x = x0; x < x1; ++x) {
                if (row[x] != 0 && (row[x] & SparseTileMemory::Unmapped) == 0) {
                    row[x] |= flags;
                    ++t.unmapped_tiles;
                    t.unmapped_new += newer ? 1 : 0;
                    (newer ? t.unmapped_new_tick : t.unmapped_tick) = tick;
                }
            }
        }
    }
}

u64 Image::UnbindUnmappedTiles() {
    SparseTileMemory& t = *sparse_layers.tiles;
    SparseLayerMemory& s = sparse_layers;
    // The unbind is issued before the command buffer being recorded, and nothing orders it
    // after work of earlier submissions still on the GPU: draws recorded before the game
    // unmapped a tile must not lose it, nor see what a later bind puts into its heap slot.
    SettleTileSlots();
    const auto promote = [&t] {
        // The newer batch becomes the older one.
        for (u32& slot : t.slot) {
            slot &= ~SparseTileMemory::UnmappedNew;
        }
        t.unmapped_tick = t.unmapped_new_tick;
        t.unmapped_new = 0;
    };
    if (t.unmapped_tiles != 0 && t.unmapped_tiles == t.unmapped_new) {
        promote(); // (the older batch was mapped again)
    }
    // (IsFreeRecorded: a mark may come inside a record window, whose work a later tick submits.)
    if (t.unmapped_tiles == t.unmapped_new || !scheduler->IsFreeRecorded(t.unmapped_tick) ||
        Common::HostFault::GpuUnfinished()) {
        return 0;
    }
    constexpr u32 OldMask = SparseTileMemory::Unmapped | SparseTileMemory::UnmappedNew;
    std::vector<VkSparseImageMemoryBind> image_binds;
    std::vector<VkSparseMemoryBind> opaque_binds;
    const u64 tile = s.requirements.alignment;
    const u64 bound_before = s.bound_bytes;
    const u32 layers = static_cast<u32>(t.layer_bound.size());
    for (u32 layer = 0; layer < layers; ++layer) {
        for (u32 level = 0; level < t.tail_lod && t.layer_bound[layer] != 0; ++level) {
            const u32 level_width = (std::max)(s.width >> level, 1U);
            const u32 level_height = (std::max)(s.height >> level, 1U);
            for (u32 y = 0; y < t.level_y[level]; ++y) {
                u32* const row = t.slot.data() + size_t{layer} * t.layer_tiles +
                                 t.level_base[level] + size_t{y} * t.level_x[level];
                for (u32 x = 0; x < t.level_x[level];) {
                    if ((row[x] & OldMask) != SparseTileMemory::Unmapped) {
                        ++x;
                        continue;
                    }
                    u32 end = x;
                    u32 freed_slots = 0;
                    while (end < t.level_x[level] &&
                           (row[end] & OldMask) == SparseTileMemory::Unmapped) {
                        freed_slots += ReleaseTileSlot((row[end] & SparseTileMemory::SlotMask) - 1);
                        row[end] = 0;
                        if (!t.remap_tick.empty()) {
                            t.remap_tick[static_cast<size_t>(row - t.slot.data()) + end] = 0;
                        }
                        ++end;
                    }
                    const u32 count = end - x;
                    image_binds.push_back(VkSparseImageMemoryBind{
                        .subresource{
                            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                            .mipLevel = level,
                            .arrayLayer = layer,
                        },
                        .offset{static_cast<s32>(x * s.tile_width),
                                static_cast<s32>(y * s.tile_height), 0},
                        .extent{(std::min)(count * s.tile_width, level_width - x * s.tile_width),
                                (std::min)(s.tile_height, level_height - y * s.tile_height), 1},
                        .memory = VK_NULL_HANDLE,
                        .memoryOffset = 0,
                        .flags = 0,
                    });
                    s.bound_bytes -= freed_slots * tile; // (a shared slot stays with the others)
                    t.layer_bound[layer] -= count;
                    x = end;
                }
            }
        }
        // (The layer's mip tail stays, 16 KiB or so: a layer may be mapped in its tail alone,
        // which no tile says.)
    }
    t.unmapped_tiles = t.unmapped_new;
    if (t.unmapped_new != 0) {
        promote();
    }
    RecordSparseBinds(std::move(image_binds), std::move(opaque_binds));
    return bound_before - s.bound_bytes;
}

u64 Image::MissingTiles(std::span<const VideoCommon::ImageRect> rects) const {
    const SparseTileMemory& t = *sparse_layers.tiles;
    const SparseLayerMemory& s = sparse_layers;
    u64 missing = 0;
    for (const VideoCommon::ImageRect& rect : rects) {
        const u32 layer = static_cast<u32>(rect.layer);
        const u32 level = static_cast<u32>(rect.level);
        if (layer >= t.layer_bound.size() || level >= s.levels) {
            continue;
        }
        if (level >= t.tail_lod) {
            missing += s.layer_memory[layer] == VK_NULL_HANDLE ? 1 : 0;
            continue;
        }
        const u32 x1 = (std::min)(Common::DivCeil(rect.x + rect.width, s.tile_width),
                                  t.level_x[level]);
        const u32 y1 = (std::min)(Common::DivCeil(rect.y + rect.height, s.tile_height),
                                  t.level_y[level]);
        for (u32 y = rect.y / s.tile_height; y < y1; ++y) {
            const u32* const row = t.slot.data() + size_t{layer} * t.layer_tiles +
                                   t.level_base[level] + size_t{y} * t.level_x[level];
            for (u32 x = rect.x / s.tile_width; x < x1; ++x) {
                missing += row[x] == 0 ? 1 : 0;
            }
        }
    }
    return missing;
}

std::vector<u32> Image::BindLayers(std::span<const u32> layers) {
    SparseLayerMemory& s = sparse_layers;
    std::vector<u32> bound;
    if (s.layer_memory.empty()) {
        return bound;
    }
    if (s.tiles != nullptr) {
        return BindLayerTiles(layers);
    }
    const Device& device = runtime->device;
    const u64 tile = s.requirements.alignment;
    const u32 tail_lod = (std::min)(s.sparse.imageMipTailFirstLod, s.levels);
    const bool has_tail = tail_lod < s.levels;
    const bool single_tail =
        (s.sparse.formatProperties.flags & VK_SPARSE_IMAGE_FORMAT_SINGLE_MIPTAIL_BIT) != 0;
    const VkDeviceSize cap = SparseLayersCap(device);
    std::vector<VkSparseImageMemoryBind> image_binds;
    std::vector<VkSparseMemoryBind> opaque_binds;
    const bool tail_was_bound = s.tail_memory != VK_NULL_HANDLE;
    std::vector<u32> fresh; // Layers given memory by this call
    // A failed bind leaves the layers as they were, so the next call tries them again.
    const auto roll_back = [&] {
        for (const u32 layer : fresh) {
            s.allocator->FreeSparseMemory(s.layer_memory[layer]);
            s.layer_memory[layer] = VK_NULL_HANDLE;
            s.bound_bytes -= s.layer_bytes;
        }
        if (s.tail_memory != VK_NULL_HANDLE && !tail_was_bound) {
            s.allocator->FreeSparseMemory(s.tail_memory);
            s.tail_memory = VK_NULL_HANDLE;
        }
    };
    u32 over_cap = 0;
    for (const u32 layer : layers) {
        if (s.layer_memory[layer] != VK_NULL_HANDLE) {
            bound.push_back(layer);
            continue;
        }
        if (s.bound_bytes + s.layer_bytes > cap) {
            ++over_cap;
            continue;
        }
        const VkMemoryRequirements requirements{
            .size = s.layer_bytes,
            .alignment = tile,
            .memoryTypeBits = s.requirements.memoryTypeBits,
        };
        VkDeviceMemory memory{};
        VkDeviceSize offset{};
        const VmaAllocation allocation = s.allocator->AllocateSparseMemory(requirements, memory, offset);
        if (allocation == VK_NULL_HANDLE) {
            // Retried on every use of the image until it succeeds.
            VideoCommon::Nx2Diag::Note(VideoCommon::Nx2Diag::Counter::SparseOom, [&] {
                return fmt::format("sparse layered image {:#x}: layer {} not backed (out of "
                                   "device memory)", gpu_addr, layer);
            });
            static u32 logged{};
            if (logged++ < 64) {
                LOG_WARNING(Render_Vulkan, "Sparse layered image {:#x}: out of device memory",
                            gpu_addr);
            }
            break;
        }
        s.layer_memory[layer] = allocation;
        s.bound_bytes += s.layer_bytes;
        fresh.push_back(layer);
        for (u32 level = 0; level < tail_lod; ++level) {
            const u32 width = (std::max)(s.width >> level, 1U);
            const u32 height = (std::max)(s.height >> level, 1U);
            image_binds.push_back(VkSparseImageMemoryBind{
                .subresource{
                    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                    .mipLevel = level,
                    .arrayLayer = layer,
                },
                .offset{0, 0, 0},
                .extent{width, height, 1},
                .memory = memory,
                .memoryOffset = offset,
                .flags = 0,
            });
            offset += u64{Common::DivCeil(width, s.tile_width)} *
                      Common::DivCeil(height, s.tile_height) * tile;
        }
        if (has_tail && !single_tail) {
            opaque_binds.push_back(VkSparseMemoryBind{
                .resourceOffset = s.sparse.imageMipTailOffset + layer * s.sparse.imageMipTailStride,
                .size = s.sparse.imageMipTailSize,
                .memory = memory,
                .memoryOffset = offset,
                .flags = 0,
            });
        }
        bound.push_back(layer);
    }
    if (over_cap != 0) {
        // Those layers read zero: anything written to them is lost.
        TextureCacheRuntime::SparseBindStats& stats = runtime->sparse_bind_stats;
        ++stats.cap_hits;
        stats.cap_layers += over_cap;
        if (stats.cap_hits <= 256) {
            LOG_ERROR(Render_Vulkan,
                      "Sparse layered image {:#x}: CAP HIT, {} MiB bound (cap {} MiB), {} of {} "
                      "layers asked for stay without memory",
                      gpu_addr, s.bound_bytes >> 20, cap >> 20, over_cap, layers.size());
        }
    }
    if (has_tail && single_tail && s.tail_memory == VK_NULL_HANDLE && !bound.empty()) {
        const VkMemoryRequirements requirements{
            .size = Common::AlignUp(s.sparse.imageMipTailSize, tile),
            .alignment = tile,
            .memoryTypeBits = s.requirements.memoryTypeBits,
        };
        VkDeviceMemory memory{};
        VkDeviceSize offset{};
        s.tail_memory = s.allocator->AllocateSparseMemory(requirements, memory, offset);
        if (s.tail_memory != VK_NULL_HANDLE) {
            opaque_binds.push_back(VkSparseMemoryBind{
                .resourceOffset = s.sparse.imageMipTailOffset,
                .size = s.sparse.imageMipTailSize,
                .memory = memory,
                .memoryOffset = offset,
                .flags = 0,
            });
        } else {
            VideoCommon::Nx2Diag::Note(VideoCommon::Nx2Diag::Counter::SparseOom, [&] {
                return fmt::format("sparse layered image {:#x}: mip tail not backed (out of "
                                   "device memory)", gpu_addr);
            });
            static u32 logged{};
            if (logged++ < 64) {
                LOG_WARNING(Render_Vulkan, "Sparse layered image {:#x}: out of device memory for "
                                           "the mip tail",
                            gpu_addr);
            }
            roll_back();
            return {};
        }
    }
    if (image_binds.empty() && opaque_binds.empty()) {
        return bound;
    }
    const VkSparseImageMemoryBindInfo image_bind_info{
        .image = *original_image,
        .bindCount = static_cast<u32>(image_binds.size()),
        .pBinds = image_binds.data(),
    };
    const VkSparseImageOpaqueMemoryBindInfo opaque_bind_info{
        .image = *original_image,
        .bindCount = static_cast<u32>(opaque_binds.size()),
        .pBinds = opaque_binds.data(),
    };
    const VkBindSparseInfo bind_info{
        .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
        .pNext = nullptr,
        .waitSemaphoreCount = 0,
        .pWaitSemaphores = nullptr,
        .bufferBindCount = 0,
        .pBufferBinds = nullptr,
        .imageOpaqueBindCount = opaque_binds.empty() ? 0U : 1U,
        .pImageOpaqueBinds = opaque_binds.empty() ? nullptr : &opaque_bind_info,
        .imageBindCount = image_binds.empty() ? 0U : 1U,
        .pImageBinds = image_binds.empty() ? nullptr : &image_bind_info,
        .signalSemaphoreCount = 0,
        .pSignalSemaphores = nullptr,
    };
    // Bound before the command buffer that uploads the layers is submitted (as the multi-range
    // buffer cache does).
    vk::Fence fence = device.GetLogical().CreateFence(VkFenceCreateInfo{
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
    });
    VkResult result;
    {
        std::scoped_lock lock{scheduler->submit_mutex};
        result = device.GetGraphicsQueue().BindSparse(bind_info, *fence);
    }
    TextureCacheRuntime::SparseBindStats& stats = runtime->sparse_bind_stats;
    ++stats.bind_calls;
    Common::MemCensus::Add(Common::MemCensus::Gauge::SparseBinds, 1);
    Common::MemCensus::NoteEvent(0, true);
    if (result != VK_SUCCESS) {
        LOG_ERROR(Render_Vulkan, "Sparse layered image {:#x}: binding failed ({})", gpu_addr,
                  static_cast<int>(result));
        roll_back();
        return {};
    }
    const auto wait_start = std::chrono::steady_clock::now();
    {
        VideoCommon::Nx2Perf::BackHostWaitScope back_wait{&VideoCommon::GpuSplit::IsBackThread};
        fence.Wait();
    }
    const u64 wait_ns = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                             std::chrono::steady_clock::now() - wait_start)
                                             .count());
    stats.fence_wait_ns += wait_ns;
    stats.max_fence_wait_ns = (std::max)(stats.max_fence_wait_ns, wait_ns);
    return bound;
}

VkImageView Image::StorageImageLayerView(s32 level, u32 layer) {
    const u32 layers = static_cast<u32>(info.resources.layers);
    if (storage_layer_views.empty()) {
        storage_layer_views.resize(storage_image_views.size() * layers);
    }
    auto& view = storage_layer_views[static_cast<size_t>(level) * layers + layer];
    if (!view) {
        view = MakeStorageView(runtime->device.GetLogical(), level, *(this->*current_image),
                               VK_FORMAT_A8B8G8R8_UNORM_PACK32, layer, 1);
    }
    return *view;
}

bool Image::IsRescaled() const noexcept {
    return True(flags & ImageFlagBits::Rescaled);
}

bool Image::ScaleUp(bool ignore) {
    const auto& resolution = runtime->resolution;
    if (!resolution.active) {
        return false;
    }
    if (True(flags & ImageFlagBits::Rescaled)) {
        return false;
    }
    ASSERT(info.type != ImageType::Linear);
    flags |= ImageFlagBits::Rescaled;
    has_scaled = true;
    if (!scaled_image) {
        const bool is_2d = info.type == ImageType::e2D;
        const u32 scaled_width = resolution.ScaleUp(info.size.width);
        const u32 scaled_height = is_2d ? resolution.ScaleUp(info.size.height) : info.size.height;
        auto scaled_info = info;
        scaled_info.size.width = scaled_width;
        scaled_info.size.height = scaled_height;
        scaled_image = MakeImage(runtime->device, runtime->memory_allocator, scaled_info,
                                 runtime->ViewFormats(info.format));
        // EDEN_NX2_COH_CENSUS: the oracle knows the image by the handle it was born with
        VideoCommon::CohDir::ProdImageAlias(reinterpret_cast<u64>(*original_image),
                                           reinterpret_cast<u64>(*scaled_image));
        VideoCommon::CohCensus::ImageAlias(reinterpret_cast<u64>(*original_image),
                                           reinterpret_cast<u64>(*scaled_image));
        ignore = false;
    }
    current_image = &Image::scaled_image;
    if (ignore) {
        return true;
    }
    if (aspect_mask == 0) {
        aspect_mask = ImageAspectMask(info.format);
    }
    if (NeedsScaleHelper()) {
        if (!BlitScaleHelper(true)) {
            current_image = &Image::original_image;
            return false;
        }
    } else {
        BlitScale(*scheduler, *original_image, *scaled_image, info, aspect_mask, resolution);
    }
    return true;
}

bool Image::ScaleDown(bool ignore) {
    const auto& resolution = runtime->resolution;
    if (!resolution.active) {
        return false;
    }
    if (False(flags & ImageFlagBits::Rescaled)) {
        return false;
    }
    ASSERT(info.type != ImageType::Linear);
    flags &= ~ImageFlagBits::Rescaled;
    current_image = &Image::original_image;
    if (ignore) {
        return true;
    }
    if (aspect_mask == 0) {
        aspect_mask = ImageAspectMask(info.format);
    }
    if (NeedsScaleHelper()) {
        if (!BlitScaleHelper(false)) {
            current_image = &Image::scaled_image;
            flags |= ImageFlagBits::Rescaled;
            return false;
        }
    } else {
        BlitScale(*scheduler, *scaled_image, *original_image, info, aspect_mask, resolution, false);
    }
    return true;
}

bool Image::BlitScaleHelper(bool scale_up) {
    using namespace VideoCommon;
    static constexpr auto BLIT_OPERATION = Tegra::Engines::Fermi2D::Operation::SrcCopy;
    const bool is_color{aspect_mask == VK_IMAGE_ASPECT_COLOR_BIT};
    const bool is_bilinear{is_color && !IsPixelFormatInteger(info.format)};
    const auto operation = is_bilinear ? Tegra::Engines::Fermi2D::Filter::Bilinear
                                       : Tegra::Engines::Fermi2D::Filter::Point;

    const bool is_2d = info.type == ImageType::e2D;
    const auto& resolution = runtime->resolution;
    const u32 scaled_width = resolution.ScaleUp(info.size.width);
    const u32 scaled_height = is_2d ? resolution.ScaleUp(info.size.height) : info.size.height;
    std::unique_ptr<ImageView>& blit_view = scale_up ? scale_view : normal_view;
    std::optional<Framebuffer>& blit_framebuffer = scale_up ? scale_framebuffer : normal_framebuffer;
    if (!blit_view) {
        const auto view_info = ImageViewInfo(ImageViewType::e2D, info.format);
        blit_view = std::make_unique<ImageView>(*runtime, view_info, NULL_IMAGE_ID, *this);
    }

    const auto [samples_x, samples_y] = VideoCommon::SamplesLog2(info.num_samples);
    const u32 src_width = (scale_up ? info.size.width : scaled_width) >> samples_x;
    const u32 src_height = (scale_up ? info.size.height : scaled_height) >> samples_y;
    const u32 dst_width = (scale_up ? scaled_width : info.size.width) >> samples_x;
    const u32 dst_height = (scale_up ? scaled_height : info.size.height) >> samples_y;
    const Region2D src_region{
        .start = {0, 0},
        .end = {s32(src_width), s32(src_height)},
    };
    const Region2D dst_region{
        .start = {0, 0},
        .end = {s32(dst_width), s32(dst_height)},
    };
    const VkExtent2D extent{
        .width = (std::max)(scaled_width, info.size.width) >> samples_x,
        .height = (std::max)(scaled_height, info.size.height) >> samples_y,
    };

    auto* view_ptr = blit_view.get();
    if (aspect_mask == VK_IMAGE_ASPECT_COLOR_BIT) {
        if (!blit_framebuffer)
            blit_framebuffer.emplace(*runtime, view_ptr, nullptr, extent, scale_up);
        if (info.num_samples > 1) {
            runtime->blit_image_helper.BlitColorMSAA(&*blit_framebuffer, *blit_view,
                dst_region, src_region);
        } else {
            runtime->blit_image_helper.BlitColor(&*blit_framebuffer, *blit_view,
                dst_region, src_region, operation, BLIT_OPERATION);
        }
    } else if ((aspect_mask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0) {
        if (!blit_framebuffer)
            blit_framebuffer.emplace(*runtime, nullptr, view_ptr, extent, scale_up);
        const bool has_stencil = (aspect_mask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
        const bool can_blit_stencil =
            has_stencil && runtime->device.IsExtShaderStencilExportSupported();
        if (info.num_samples > 1) {
            runtime->blit_image_helper.BlitDepthStencilMSAA(&*blit_framebuffer, *blit_view,
                dst_region, src_region);
        } else if (can_blit_stencil) {
            runtime->blit_image_helper.BlitDepthStencil(&*blit_framebuffer, *blit_view,
                dst_region, src_region, operation, BLIT_OPERATION);
        } else {
            runtime->blit_image_helper.BlitDepth(&*blit_framebuffer, *blit_view, dst_region,
                                                 src_region);
        }
    } else {
        // TODO: Use helper blits where applicable
        flags &= ~ImageFlagBits::Rescaled;
        LOG_ERROR(Render_Vulkan, "Device does not support scaling format {}", info.format);
        return false;
    }
    return true;
}

bool Image::NeedsScaleHelper() const {
    const auto& device = runtime->device;
    if (info.num_samples > 1) {
        return true;
    }
    static constexpr auto OPTIMAL_FORMAT = FormatType::Optimal;
    const auto vk_format =
        MaxwellToVK::SurfaceFormat(device, OPTIMAL_FORMAT, false, info.format).format;
    const auto blit_usage = VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
    const bool needs_blit_helper = !device.IsFormatSupported(vk_format, blit_usage, OPTIMAL_FORMAT);
    return needs_blit_helper;
}

ImageView::ImageView(TextureCacheRuntime& runtime, const VideoCommon::ImageViewInfo& info,
                     ImageId image_id_, Image& image)
    : VideoCommon::ImageViewBase{info, image.info, image_id_, image.gpu_addr},
      device{&runtime.device}, image_handle{image.Handle()},
      samples(ConvertSampleCount(image.info.num_samples)) {
    using Shader::TextureType;

    const VkImageAspectFlags aspect_mask = ImageViewAspectMask(info);
    has_depth_aspect = (aspect_mask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
    std::array<SwizzleSource, 4> swizzle{
        SwizzleSource::R,
        SwizzleSource::G,
        SwizzleSource::B,
        SwizzleSource::A,
    };
    if (!info.IsRenderTarget()) {
        swizzle = info.Swizzle();
        TryTransformSwizzleIfNeeded(format, swizzle,
                        device->MustEmulateBGR565(),
                        !device->IsExt4444FormatsSupported());
        if ((aspect_mask & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0) {
            std::ranges::transform(swizzle, swizzle.begin(), ConvertGreenRed);
            SanitizeDepthStencilSwizzle(swizzle, device->SupportsDepthStencilSwizzleOne());
        }
    }
    auto format_info = MaxwellToVK::SurfaceFormat(*device, FormatType::Optimal, true, format);
    if (IsHugeAstcArray(*device, image.info)) {
        format_info.format = VideoCore::Surface::IsPixelFormatSRGB(format)
                                 ? VK_FORMAT_A8B8G8R8_SRGB_PACK32
                                 : VK_FORMAT_A8B8G8R8_UNORM_PACK32;
    } else if (IsOpaqueBc1Astc(*device, image.info) && IsPixelFormatASTC(format)) {
        format_info.format = VideoCore::Surface::IsPixelFormatSRGB(format)
                                 ? VK_FORMAT_BC1_RGBA_SRGB_BLOCK
                                 : VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
    }
    if (device->ApiVersion() >= VK_API_VERSION_1_3) {
        const VkFormatProperties3 properties3 =
            device->GetPhysical().GetFormatProperties3(format_info.format);
        supports_depth_comparison =
            (properties3.optimalTilingFeatures &
             VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT) != 0;
        supports_minmax_filter = (properties3.optimalTilingFeatures &
                                  VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_MINMAX_BIT) != 0;
    } else {
        supports_depth_comparison = true;
        supports_minmax_filter =
            (device->GetPhysical().GetFormatProperties(format_info.format).optimalTilingFeatures &
             VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT) != 0;
    }
    requires_border_color_format = NeedsExplicitBorderColorFormat(format_info.format);
    swizzle_mapping = VkComponentMapping{
        .r = ComponentSwizzle(swizzle[0]),
        .g = ComponentSwizzle(swizzle[1]),
        .b = ComponentSwizzle(swizzle[2]),
        .a = ComponentSwizzle(swizzle[3]),
    };
    has_identity_swizzle = swizzle[0] == SwizzleSource::R && swizzle[1] == SwizzleSource::G &&
                           swizzle[2] == SwizzleSource::B && swizzle[3] == SwizzleSource::A;
    const VkImageUsageFlags requested_view_usage = ImageUsageFlags(format_info, format);
    const VkImageUsageFlags image_usage = image.UsageFlags();
    const VkImageUsageFlags clamped_view_usage = requested_view_usage & image_usage;
    const VkImageViewUsageCreateInfo image_view_usage{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
        .pNext = nullptr,
        .usage = clamped_view_usage,
    };
    const VkImageViewASTCDecodeModeEXT astc_decode_mode{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_ASTC_DECODE_MODE_EXT,
        .pNext = &image_view_usage,
        .decodeMode = VK_FORMAT_R8G8B8A8_UNORM,
    };
    const void* view_next = &image_view_usage;
    if (device->IsExtAstcDecodeModeSupported() && IsLdrAstcFormat(format_info.format)) {
        view_next = &astc_decode_mode;
    }
    const VkImageViewCreateInfo create_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .pNext = view_next,
        .flags = 0,
        .image = image.Handle(),
        .viewType = VkImageViewType{},
        .format = format_info.format,
        .components = swizzle_mapping,
        .subresourceRange = MakeSubresourceRange(aspect_mask, HostRange(image, info.range)),
    };
    dep_level = create_info.subresourceRange.baseMipLevel;
    dep_levels = create_info.subresourceRange.levelCount;
    const auto create = [&](TextureType tex_type, std::optional<u32> num_layers) {
        VkImageViewCreateInfo ci{create_info};
        ci.viewType = ImageViewType(tex_type);
        if (num_layers) {
            ci.subresourceRange.layerCount = *num_layers;
        }
        vk::ImageView handle = device->GetLogical().CreateImageView(ci);
        if (device->HasDebuggingToolAttached()) {
            handle.SetObjectNameEXT(VideoCommon::Name(*this, gpu_addr).c_str());
        }
        image_views[static_cast<size_t>(tex_type)] = std::move(handle);
    };
    switch (info.type) {
    case VideoCommon::ImageViewType::e1D:
    case VideoCommon::ImageViewType::e1DArray:
        create(TextureType::Color1D, 1);
        create(TextureType::ColorArray1D, std::nullopt);
        render_target = Handle(TextureType::ColorArray1D);
        break;
    case VideoCommon::ImageViewType::e2D:
    case VideoCommon::ImageViewType::e2DArray:
    case VideoCommon::ImageViewType::Rect:
        create(TextureType::Color2D, 1);
        create(TextureType::ColorArray2D, std::nullopt);
        render_target = Handle(Shader::TextureType::ColorArray2D);
        break;
    case VideoCommon::ImageViewType::e3D:
        create(TextureType::Color3D, std::nullopt);
        render_target = Handle(Shader::TextureType::Color3D);
        break;
    case VideoCommon::ImageViewType::Cube:
    case VideoCommon::ImageViewType::CubeArray:
        create(TextureType::ColorCube, 6);
        create(TextureType::ColorArrayCube, std::nullopt);
        break;
    case VideoCommon::ImageViewType::Buffer:
        ASSERT(false);
        break;
    }
}

ImageView::ImageView(TextureCacheRuntime& runtime, const VideoCommon::ImageViewInfo& info, ImageId image_id_, Image& image, const SlotVector<Image>& slot_imgs)
    : ImageView{runtime, info, image_id_, image}
{
    slot_images = &slot_imgs;
}

ImageView::ImageView(TextureCacheRuntime& runtime, const VideoCommon::ImageInfo& info,
                     const VideoCommon::ImageViewInfo& view_info, GPUVAddr gpu_addr_)
    : VideoCommon::ImageViewBase{info, view_info, gpu_addr_},
      buffer_size{static_cast<u32>(VideoCommon::CalculateGuestSizeInBytes(info))} {}

ImageView::ImageView(TextureCacheRuntime& runtime, const VideoCommon::NullImageViewParams& params)
    : VideoCommon::ImageViewBase{params}, device{&runtime.device} {
    if (device->HasNullDescriptor()) {
        return;
    }

    // Handle fallback for devices without nullDescriptor
    ImageInfo info{};
    info.format = PixelFormat::A8B8G8R8_UNORM;

    null_image = MakeImage(*device, runtime.memory_allocator, info, {});
    image_handle = *null_image;
    for (u32 i = 0; i < Shader::NUM_TEXTURE_TYPES; i++) {
        image_views[i] = MakeView(VK_FORMAT_A8B8G8R8_UNORM_PACK32, VK_IMAGE_ASPECT_COLOR_BIT);
    }
}

ImageView::~ImageView() = default;

VkImageView ImageView::DepthView() {
    if (!image_handle) {
        return VK_NULL_HANDLE;
    }
    if (depth_view) {
        return *depth_view;
    }
    const auto& info = MaxwellToVK::SurfaceFormat(*device, FormatType::Optimal, true, format);
    depth_view = MakeView(info.format, VK_IMAGE_ASPECT_DEPTH_BIT);
    return *depth_view;
}

VkImageView ImageView::StencilView() {
    if (!image_handle) {
        return VK_NULL_HANDLE;
    }
    if (stencil_view) {
        return *stencil_view;
    }
    const auto& info = MaxwellToVK::SurfaceFormat(*device, FormatType::Optimal, true, format);
    stencil_view = MakeView(info.format, VK_IMAGE_ASPECT_STENCIL_BIT);
    return *stencil_view;
}

VkImageView ImageView::ColorView() {
    if (!image_handle) {
        return VK_NULL_HANDLE;
    }
    if (color_view) {
        return *color_view;
    }
    color_view = MakeView(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT);
    return *color_view;
}

VkImageView ImageView::StorageView(Shader::TextureType texture_type,
                                   Shader::ImageFormat image_format) {
    if (image_handle) {
        if (image_format == Shader::ImageFormat::Typeless) {
            if (!typeless_storage_view) {
                auto info = MaxwellToVK::SurfaceFormat(*device, FormatType::Optimal, true, format);
                typeless_storage_view = MakeView(info.format, VK_IMAGE_ASPECT_COLOR_BIT, texture_type);
            }
            return *typeless_storage_view;
        }
        const bool is_signed = image_format == Shader::ImageFormat::R8_SINT
            || image_format == Shader::ImageFormat::R16_SINT;
        if (!storage_views)
            storage_views.emplace();
        auto& views{is_signed ? storage_views->signeds : storage_views->unsigneds};
        auto& view{views[size_t(texture_type)]};
        if (!view)
            view = MakeView(Format(image_format), VK_IMAGE_ASPECT_COLOR_BIT, texture_type);
        return *view;
    }
    return VK_NULL_HANDLE;
}

bool ImageView::IsRescaled() const noexcept {
    return (*slot_images)[image_id].IsRescaled();
}

vk::ImageView ImageView::MakeView(VkFormat vk_format, VkImageAspectFlags aspect_mask,
                                  std::optional<Shader::TextureType> texture_type) {
    VkImageViewType view_type = ImageViewType(type);
    VkImageSubresourceRange subresource_range = MakeSubresourceRange(aspect_mask, range);
    // The levels on the host image, as the first view took them (HostRange: an image that keeps
    // only its lower levels). A storage view of a trimmed image is then valid; a shader that
    // fetches by texel coordinate reads the kept level.
    subresource_range.baseMipLevel = dep_level;
    subresource_range.levelCount = (std::min)(subresource_range.levelCount, dep_levels);
    const auto is_3d = [](VkImageViewType t) { return t == VK_IMAGE_VIEW_TYPE_3D; };
    if (texture_type && is_3d(ImageViewType(*texture_type)) != is_3d(view_type)) {
        // A 3D view of a 2D image (or the reverse) is invalid in Vulkan and aborts on Metal; keep
        // the image's own type when the shader's declared dimension disagrees with it.
        LOG_WARNING(Render_Vulkan,
                    "Shader image type {} does not match view type {} at 0x{:x} (format={} "
                    "size={}x{}x{}), using the view type",
                    *texture_type, type, gpu_addr, format, size.width, size.height, size.depth);
        texture_type.reset();
    }
    if (texture_type) {
        view_type = ImageViewType(*texture_type);
        switch (view_type) {
        case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
        case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
        case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY:
            break;
        default:
            subresource_range.layerCount = 1;
            break;
        }
    }
    return device->GetLogical().CreateImageView({
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .image = image_handle,
        .viewType = view_type,
        .format = vk_format,
        .components{
            .r = VK_COMPONENT_SWIZZLE_IDENTITY,
            .g = VK_COMPONENT_SWIZZLE_IDENTITY,
            .b = VK_COMPONENT_SWIZZLE_IDENTITY,
            .a = VK_COMPONENT_SWIZZLE_IDENTITY,
        },
        .subresourceRange = subresource_range,
    });
}

CustomBorderColorBudget::~CustomBorderColorBudget() {
    Release();
}

CustomBorderColorBudget::CustomBorderColorBudget(CustomBorderColorBudget&& rhs) noexcept
    : device_ptr{std::exchange(rhs.device_ptr, nullptr)}, held{std::exchange(rhs.held, 0)} {}

CustomBorderColorBudget& CustomBorderColorBudget::operator=(
    CustomBorderColorBudget&& rhs) noexcept {
    if (this != &rhs) {
        Release();
        device_ptr = std::exchange(rhs.device_ptr, nullptr);
        held = std::exchange(rhs.held, 0);
    }
    return *this;
}

bool CustomBorderColorBudget::TryAcquire(const Device& device, size_t count) {
    if (!device.TryReserveCustomBorderColorSamplers(count)) {
        return false;
    }
    device_ptr = &device;
    held += count;
    return true;
}

void CustomBorderColorBudget::Release() noexcept {
    if (device_ptr != nullptr) {
        device_ptr->ReleaseCustomBorderColorSamplers(held);
    }
    device_ptr = nullptr;
    held = 0;
}

Sampler::Sampler(TextureCacheRuntime& runtime, const Tegra::Texture::TSCEntry& tsc) {
    const auto& device = runtime.device;
    device_ptr = &device;
    border_color = tsc.BorderColor();
    srgb_border_color = tsc.SrgbBorderColor();

    const f32 max_anisotropy = std::clamp(tsc.MaxAnisotropy(), 1.0f, 16.0f);
    default_anisotropy = static_cast<f32>(1U << tsc.max_anisotropy);

    const VkFilter mag_filter{MaxwellToVK::Sampler::Filter(tsc.mag_filter)};
    const VkFilter min_filter{MaxwellToVK::Sampler::Filter(tsc.min_filter)};
    const VkSamplerMipmapMode mipmap_mode{MaxwellToVK::Sampler::MipmapMode(tsc.mipmap_filter)};

    const VkSamplerAddressMode wrap_u{
        MaxwellToVK::Sampler::WrapMode(device, tsc.wrap_u, tsc.mag_filter)};
    const VkSamplerAddressMode wrap_v{
        MaxwellToVK::Sampler::WrapMode(device, tsc.wrap_v, tsc.mag_filter)};
    const VkSamplerAddressMode wrap_p{
        MaxwellToVK::Sampler::WrapMode(device, tsc.wrap_p, tsc.mag_filter)};
    const bool samples_border = wrap_u == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
                                wrap_v == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
                                wrap_p == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;

    reduction_mode = MaxwellToVK::SamplerReduction(tsc.reduction_filter);

    has_added_anisotropy = max_anisotropy > default_anisotropy;
    has_linear_filtering = mag_filter == VK_FILTER_LINEAR || min_filter == VK_FILTER_LINEAR ||
                           mipmap_mode == VK_SAMPLER_MIPMAP_MODE_LINEAR;
    has_depth_comparison = tsc.depth_compare_enabled != 0;
    has_minmax_reduction = reduction_mode != VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE_EXT;
    has_srgb_border_color = tsc.srgb_conversion != 0 && srgb_border_color != border_color;
    if (has_minmax_reduction && !device.IsExtSamplerFilterMinmaxSupported()) {
        VideoCommon::Nx2Diag::Note(VideoCommon::Nx2Diag::Counter::SamplerReductionLost, [&] {
            return fmt::format("sampler reduction {} without VK_EXT_sampler_filter_minmax: "
                               "weighted average", static_cast<u32>(tsc.reduction_filter.Value()));
        });
        has_minmax_reduction = false;
    }
    has_custom_border_colors = samples_border && device.IsCustomBorderColorUsable();
    needs_swizzle_mapping = has_custom_border_colors && device.NeedsBorderColorSwizzleMapping();

    if (has_custom_border_colors && GPU::Logging::IsActive()) {
        GPU::Logging::GPULogger::GetInstance().LogExtensionUsage(
            "VK_EXT_custom_border_color", "Sampler::Sampler");
    }
    if (device.IsExtBorderColorSwizzleSupported() && GPU::Logging::IsActive()) {
        GPU::Logging::GPULogger::GetInstance().LogExtensionUsage(
            "VK_EXT_border_color_swizzle", "Sampler::Sampler");
    }

    f32 min_lod = 0.0f;
    f32 max_lod = 0.25f;
    if (tsc.mipmap_filter != TextureMipmapFilter::None) {
        min_lod = tsc.MinLod();
        max_lod = tsc.MaxLod();
        applies_tic_lod = true;
        // EDEN_NX2_FORCE_LOD0: sample only the top mip level (debug aid for mip layout problems).
        if (static const bool force_lod0 = std::getenv("EDEN_NX2_FORCE_LOD0") != nullptr; force_lod0) {
            min_lod = 0.0f;
            max_lod = 0.25f;
            applies_tic_lod = false;
        }
    }
    base_ci = VkSamplerCreateInfo{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .magFilter = mag_filter,
        .minFilter = min_filter,
        .mipmapMode = mipmap_mode,
        .addressModeU = wrap_u,
        .addressModeV = wrap_v,
        .addressModeW = wrap_p,
        .mipLodBias = tsc.LodBias(),
        .anisotropyEnable = static_cast<VkBool32>(max_anisotropy > 1.0f),
        .maxAnisotropy = max_anisotropy,
        .compareEnable = static_cast<VkBool32>(tsc.depth_compare_enabled),
        .compareOp = MaxwellToVK::Sampler::DepthCompareFunction(tsc.depth_compare_func),
        .minLod = min_lod,
        .maxLod = max_lod,
        .borderColor = VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
        .unnormalizedCoordinates = VK_FALSE,
    };
    variants.reserve(1);
    Emplace(VariantKey{});
}

Sampler::VariantKey Sampler::MakeKey(const ImageView& image_view, bool is_depth,
                                     u16 tic_min_lod_clamp, u16 tic_mip_lod_bias) const noexcept {
    VariantKey key{};
    if (applies_tic_lod) {
        key.tic_min_lod_clamp = tic_min_lod_clamp;
        key.tic_mip_lod_bias = tic_mip_lod_bias;
    }
    key.reduce_anisotropy = has_added_anisotropy && !image_view.SupportsAnisotropy();
    key.force_nearest = has_linear_filtering && IsPixelFormatInteger(image_view.format);
    key.drop_reduction = has_minmax_reduction && !image_view.SupportsMinmaxFilter();
    key.drop_custom_border = has_custom_border_colors && image_view.RequiresBorderColorFormat();
    key.srgb_border = has_srgb_border_color && IsPixelFormatSRGB(image_view.format);
    if (needs_swizzle_mapping && !key.drop_custom_border && !image_view.HasIdentitySwizzle()) {
        const VkComponentMapping& mapping = image_view.Swizzle();
        key.swizzle = {mapping.r, mapping.g, mapping.b, mapping.a};
    }
    return key;
}

VkSampler Sampler::Find(const VariantKey& key) const noexcept {
    const auto it = std::ranges::find(variants, key, &Variant::key);
    if (it == variants.end()) {
        return VK_NULL_HANDLE;
    }
    return *it->sampler;
}

VkSampler Sampler::Emplace(VariantKey key) {
    bool custom_border = has_custom_border_colors && !key.drop_custom_border;
    if (custom_border && !custom_border_color_budget.TryAcquire(*device_ptr, 1)) {
        static bool warned_budget = false;
        if (!warned_budget) {
            warned_budget = true;
        }
        custom_border = false;
        key.drop_custom_border = true;
        key.swizzle = {};
        if (const VkSampler existing = Find(key); existing != VK_NULL_HANDLE) {
            return existing;
        }
    }

    std::array<float, 4> color = border_color;
    if (key.srgb_border) {
        color = srgb_border_color;
    }
    const VkSamplerCustomBorderColorCreateInfoEXT border_ci{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT,
        .pNext = nullptr,
        .customBorderColor = std::bit_cast<VkClearColorValue>(color),
        .format = VK_FORMAT_UNDEFINED,
    };
    const VkSamplerBorderColorComponentMappingCreateInfoEXT mapping_ci{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_BORDER_COLOR_COMPONENT_MAPPING_CREATE_INFO_EXT,
        .pNext = &border_ci,
        .components{key.swizzle[0], key.swizzle[1], key.swizzle[2], key.swizzle[3]},
        .srgb = VK_FALSE,
    };
    const void* chain = nullptr;
    if (custom_border) {
        chain = &border_ci;
        if (key.HasSwizzle()) {
            chain = &mapping_ci;
        }
    }
    const VkSamplerReductionModeCreateInfoEXT reduction_ci{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO_EXT,
        .pNext = chain,
        .reductionMode = reduction_mode,
    };
    if (has_minmax_reduction && !key.drop_reduction) {
        chain = &reduction_ci;
    }

    VkSamplerCreateInfo create_info = base_ci;
    create_info.pNext = chain;
    if (key.force_nearest) {
        create_info.magFilter = VK_FILTER_NEAREST;
        create_info.minFilter = VK_FILTER_NEAREST;
        create_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        create_info.anisotropyEnable = VK_FALSE;
        create_info.maxAnisotropy = 1.0f;
    } else if (key.reduce_anisotropy) {
        create_info.anisotropyEnable = static_cast<VkBool32>(default_anisotropy > 1.0f);
        create_info.maxAnisotropy = default_anisotropy;
    }
    // The texture header's clamp raises the minimum LOD (both relative to the view's first
    // level); a clamp above the sampler's maximum LOD wins, as the levels below it may not be
    // resident. Its bias adds to the sampler's.
    if (key.tic_min_lod_clamp != 0) {
        create_info.minLod = std::max(create_info.minLod,
                                      Tegra::Texture::TICEntry::MinLodClamp(key.tic_min_lod_clamp));
        create_info.maxLod = std::max(create_info.maxLod, create_info.minLod);
    }
    if (key.tic_mip_lod_bias != 0) {
        create_info.mipLodBias += Tegra::Texture::TICEntry::MipLodBias(key.tic_mip_lod_bias);
    }
    if (!custom_border) {
        create_info.borderColor = ConvertBorderColor(color);
    }
    variants.push_back(Variant{
        .key = key,
        .sampler = device_ptr->GetLogical().CreateSampler(create_info),
    });
    return *variants.back().sampler;
}

VkSampler Sampler::HandleFor(const ImageView& image_view, bool is_depth, u16 tic_min_lod_clamp,
                             u16 tic_mip_lod_bias) {
    if (tic_min_lod_clamp != 0) {
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::TicMinLodClampNonzero);
    }
    if (tic_mip_lod_bias != 0) {
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::TicLodBiasNonzero);
    }
    VariantKey key = MakeKey(image_view, is_depth, tic_min_lod_clamp, tic_mip_lod_bias);
    if (variants.size() >= MAX_VARIANTS) {
        key.srgb_border = false;
        key.swizzle = {};
    }
    if (const VkSampler existing = Find(key); existing != VK_NULL_HANDLE) {
        return existing;
    }
    return Emplace(key);
}

Framebuffer::Framebuffer(TextureCacheRuntime& runtime, std::span<ImageView*, NUM_RT> color_buffers,
                         ImageView* depth_buffer, const VideoCommon::RenderTargets& key)
    : render_area{VkExtent2D{
          .width = key.size.width,
          .height = key.size.height,
      }} {
    CreateFramebuffer(runtime, color_buffers, depth_buffer, key.is_rescaled);
    if (runtime.device.HasDebuggingToolAttached()) {
        framebuffer.SetObjectNameEXT(VideoCommon::Name(key).c_str());
    }
}

Framebuffer::Framebuffer(TextureCacheRuntime& runtime, ImageView* color_buffer,
                         ImageView* depth_buffer, VkExtent2D extent, bool is_rescaled_)
    : render_area{extent} {
    std::array<ImageView*, NUM_RT> color_buffers{color_buffer};
    CreateFramebuffer(runtime, color_buffers, depth_buffer, is_rescaled_);
}

Framebuffer::~Framebuffer() = default;

void Framebuffer::CreateFramebuffer(TextureCacheRuntime& runtime,
                                    std::span<ImageView*, NUM_RT> color_buffers,
                                    ImageView* depth_buffer, bool is_rescaled_) {
    boost::container::small_vector<VkImageView, NUM_RT * 2 + 2> attachments;
    RenderPassKey renderpass_key{};
    s32 num_layers = 1;
    // The fewest layers of the attachments (EDEN_NX2_FB_MIN_LAYERS).
    s32 min_layers = (std::numeric_limits<s32>::max)();

    is_rescaled = is_rescaled_;
    const auto& resolution = runtime.resolution;

    u32 width = (std::numeric_limits<u32>::max)();
    u32 height = (std::numeric_limits<u32>::max)();
    for (size_t index = 0; index < NUM_RT; ++index) {
        const ImageView* const color_buffer = color_buffers[index];
        if (!color_buffer) {
            renderpass_key.color_formats[index] = PixelFormat::Invalid;
            continue;
        }
        width = (std::min)(width, is_rescaled ? resolution.ScaleUp(color_buffer->size.width)
                                            : color_buffer->size.width);
        height = (std::min)(height, is_rescaled ? resolution.ScaleUp(color_buffer->size.height)
                                              : color_buffer->size.height);
        attachments.push_back(color_buffer->RenderTarget());
        renderpass_key.color_formats[index] = color_buffer->format;
        num_layers = (std::max)(num_layers, color_buffer->range.extent.layers);
        min_layers = (std::min)(min_layers, color_buffer->range.extent.layers);
        images[num_images] = color_buffer->ImageHandle();
        image_ranges[num_images] = MakeSubresourceRange(color_buffer);
        rt_map[index] = num_images;
        samples = color_buffer->Samples();
        ++num_images;
    }
    const size_t num_colors = attachments.size();
    VkImage depth_image = VK_NULL_HANDLE;
    VkImageAspectFlags depth_aspect_mask = 0;
    if (depth_buffer) {
        width = (std::min)(width, is_rescaled ? resolution.ScaleUp(depth_buffer->size.width)
                                            : depth_buffer->size.width);
        height = (std::min)(height, is_rescaled ? resolution.ScaleUp(depth_buffer->size.height)
                                              : depth_buffer->size.height);
        attachments.push_back(depth_buffer->RenderTarget());
        renderpass_key.depth_format = depth_buffer->format;
        num_layers = (std::max)(num_layers, depth_buffer->range.extent.layers);
        min_layers = (std::min)(min_layers, depth_buffer->range.extent.layers);
        images[num_images] = depth_buffer->ImageHandle();
        const VkImageSubresourceRange subresource_range = MakeSubresourceRange(depth_buffer);
        image_ranges[num_images] = subresource_range;
        samples = depth_buffer->Samples();
        ++num_images;
        has_depth = (subresource_range.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
        has_stencil = (subresource_range.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
        depth_image = depth_buffer->ImageHandle();
        depth_aspect_mask = subresource_range.aspectMask;
    } else {
        renderpass_key.depth_format = PixelFormat::Invalid;
    }
    if (min_layers != (std::numeric_limits<s32>::max)() && min_layers != num_layers) {
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::FbLayerMismatch);
        if (VideoCommon::Nx2Perf::FbMinLayers()) {
            num_layers = min_layers;
        }
    }
    renderpass_key.samples = samples;
    const bool do_resolve_color = ENABLE_MSAA_TILER_RESOLVE &&
        samples != VK_SAMPLE_COUNT_1_BIT && num_colors > 0 && runtime.device.IsTiler();
    renderpass_key.resolve_color = do_resolve_color;

    const bool do_resolve_depth_stencil = ENABLE_MSAA_TILER_RESOLVE &&
        samples != VK_SAMPLE_COUNT_1_BIT && depth_image != VK_NULL_HANDLE &&
        runtime.device.IsTiler() &&
        SupportsDepthStencilResolve(runtime.device, renderpass_key.depth_format);
    renderpass_key.resolve_depth_stencil = do_resolve_depth_stencil;

    discard_msaa_color =
        ENABLE_MSAA_RESOLVE_CONSUME && ENABLE_MSAA_COLOR_DISCARD && do_resolve_color;
    discard_msaa_depth_stencil = ENABLE_MSAA_RESOLVE_CONSUME &&
                                 ENABLE_MSAA_DEPTH_STENCIL_DISCARD && do_resolve_depth_stencil;

    renderpass = runtime.render_pass_cache.Get(renderpass_key);
    render_pass_key = renderpass_key;
    render_pass_cache = &runtime.render_pass_cache;
    runtime_ptr = &runtime;
    render_area.width = (std::min)(render_area.width, width);
    render_area.height = (std::min)(render_area.height, height);
    // Draws without attachments take their size from the surface clip, which games leave at
    // 32768x32768 (OoT after its intro video). Apple GPUs allow 16384 (2048 layers), and Metal
    // page-faults or loses the device on a larger framebuffer.
    render_area.width = std::clamp(render_area.width, 1U, runtime.device.GetMaxFramebufferWidth());
    render_area.height =
        std::clamp(render_area.height, 1U, runtime.device.GetMaxFramebufferHeight());
    num_layers =
        std::clamp(num_layers, 1, static_cast<s32>(runtime.device.GetMaxFramebufferLayers()));
    layers = static_cast<u32>(num_layers);

    if (do_resolve_color) {
        const u32 layers = static_cast<u32>((std::max)(num_layers, 1));
        for (size_t index = 0; index < NUM_RT; ++index) {
            const PixelFormat format = renderpass_key.color_formats[index];
            if (format == PixelFormat::Invalid) {
                continue;
            }
            const VkFormat vk_format =
                MaxwellToVK::SurfaceFormat(runtime.device, FormatType::Optimal, true, format).format;
            const VkImage msaa_image = images[rt_map[index]];
            attachments.push_back(runtime.GetOrCreateResolveShadow(
                msaa_image, vk_format, render_area, layers, VK_IMAGE_ASPECT_COLOR_BIT));
            resolve_shadow_written[num_resolve_shadows] = runtime.ResolveShadowImage(msaa_image);
            resolve_shadow_images[num_resolve_shadows++] = msaa_image;
        }
    }

    if (do_resolve_depth_stencil) {
        const u32 layers = static_cast<u32>((std::max)(num_layers, 1));
        const VkFormat vk_format =
            MaxwellToVK::SurfaceFormat(runtime.device, FormatType::Optimal, true,
                                       renderpass_key.depth_format)
                .format;
        attachments.push_back(runtime.GetOrCreateResolveShadow(depth_image, vk_format, render_area,
                                                               layers, depth_aspect_mask));
        resolve_shadow_written[num_resolve_shadows] = runtime.ResolveShadowImage(depth_image);
        resolve_shadow_images[num_resolve_shadows++] = depth_image;
    }

    num_color_buffers = static_cast<u32>(num_colors);
    framebuffer = runtime.device.GetLogical().CreateFramebuffer({
        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .renderPass = renderpass,
        .attachmentCount = static_cast<u32>(attachments.size()),
        .pAttachments = attachments.data(),
        .width = render_area.width,
        .height = render_area.height,
        .layers = static_cast<u32>((std::max)(num_layers, 1)),
    });
}

void Framebuffer::MarkResolveShadowsUpToDate() const {
    if (runtime_ptr == nullptr) {
        return;
    }
    for (u32 index = 0; index < num_resolve_shadows; ++index) {
        runtime_ptr->MarkResolveShadowUpToDate(resolve_shadow_images[index]);
    }
}

VkRenderPass Framebuffer::RenderPassVariant(u32 color_clear_mask, bool depth_stencil_clear,
                                            u32 color_discard_mask,
                                            bool depth_stencil_discard) const {
    if (color_clear_mask == 0 && !depth_stencil_clear && color_discard_mask == 0 &&
        !depth_stencil_discard) {
        return renderpass;
    }
    static_assert(NUM_RT <= 8);
    const u32 variant_key = color_clear_mask | (color_discard_mask << 8) |
                            (static_cast<u32>(depth_stencil_clear) << 16) |
                            (static_cast<u32>(depth_stencil_discard) << 17);
    for (u32 index = 0; index < num_memoized_variants; ++index) {
        if (variant_keys[index] == variant_key) {
            return variant_render_passes[index];
        }
    }
    RenderPassKey key = render_pass_key;
    key.color_clear_mask = color_clear_mask;
    key.depth_stencil_clear = depth_stencil_clear;
    key.color_discard_mask = color_discard_mask;
    key.depth_stencil_discard = depth_stencil_discard;
    const VkRenderPass variant = render_pass_cache->Get(key);
    if (num_memoized_variants < variant_keys.size()) {
        variant_keys[num_memoized_variants] = variant_key;
        variant_render_passes[num_memoized_variants] = variant;
        ++num_memoized_variants;
    }
    return variant;
}

bool TextureCacheRuntime::XferSupports(const Image& image) const noexcept {
    const ImageInfo& info = image.info;
    constexpr ImageFlagBits refused =
        ImageFlagBits::Converted | ImageFlagBits::AcceleratedUpload | ImageFlagBits::Rescaled |
        ImageFlagBits::Sparse | ImageFlagBits::Unbacked | ImageFlagBits::TrimmedLevels |
        ImageFlagBits::UnwrittenSparse | ImageFlagBits::SparseLayers |
        ImageFlagBits::AsynchronousDecode | ImageFlagBits::NonContiguous |
        ImageFlagBits::Remapped;
    // A combined depth-stencil format is refused: the image <-> buffer copies of both aspects
    // take one buffer offset (TransformBufferImageCopies), so the stencil bytes lie over the
    // depth's. Until the aspects are packed apart there is no defined byte layout to transfer.
    const SurfaceType type = VideoCore::Surface::GetFormatType(info.format);
    if (!bl_copy_pass || !xfer_formats[static_cast<size_t>(info.format)] ||
        True(image.flags & refused) || info.num_samples != 1 || info.size.depth != 1 ||
        type == SurfaceType::DepthStencil || type == SurfaceType::Invalid) {
        return false;
    }
    const u32 bytes_per_block = BytesPerBlock(info.format);
    const VideoCommon::Extent2D tile{VideoCore::Surface::DefaultBlockWidth(info.format),
                                     VideoCore::Surface::DefaultBlockHeight(info.format)};
    if (info.type == ImageType::Linear) {
        // (one level and one layer: the pitch describes nothing else)
        return type == SurfaceType::ColorTexture && tile.width == 1 && tile.height == 1 &&
               info.resources.levels == 1 && info.resources.layers == 1 &&
               info.pitch % bytes_per_block == 0 &&
               info.pitch >= info.size.width * bytes_per_block;
    }
    if (info.type != ImageType::e2D || info.block.depth != 0 ||
        !std::has_single_bit(bytes_per_block) || bytes_per_block > 16) {
        return false;
    }
    if (type != SurfaceType::ColorTexture) {
        // A depth or stencil copy takes buffer offsets that are multiples of 4
        // (VUID-vkCmdCopyBufferToImage-srcImage-07978): every level's offset in the linear
        // layout must be one (the staging offsets are multiples of 16)
        try {
            for (const BufferImageCopy& copy : VideoCommon::FullDownloadCopies(info)) {
                if (copy.buffer_offset % 4 != 0) {
                    return false;
                }
            }
        } catch (...) {
            return false;
        }
    }
    return true;
}

boost::container::small_vector<BufferImageCopy, 16> TextureCacheRuntime::XferCopies(
    const ImageInfo& info) {
    auto copies = VideoCommon::FullDownloadCopies(info);
    if (info.type != ImageType::Linear) {
        const VideoCommon::Extent2D tile{VideoCore::Surface::DefaultBlockWidth(info.format),
                                         VideoCore::Surface::DefaultBlockHeight(info.format)};
        for (BufferImageCopy& copy : copies) {
            copy.buffer_row_length = Common::AlignUp(copy.buffer_row_length, tile.width);
            copy.buffer_image_height = Common::AlignUp(copy.buffer_image_height, tile.height);
        }
    }
    return copies;
}

void TextureCacheRuntime::XferLayout(const ImageInfo& info, VkBuffer linear,
                                     VkDeviceSize linear_offset, VkBuffer guest,
                                     VkDeviceSize guest_offset, VkDeviceSize guest_size,
                                     bool native_tiling, bool to_guest) {
    // One dispatch per layer of a level, with the layout SwizzleBlockLinearLayers and
    // UnswizzleImage give that level (texture_cache/util.cpp, textures/decoders.cpp SwizzleImpl)
    using Tegra::Texture::GOB_SIZE_SHIFT;
    using Tegra::Texture::GOB_SIZE_X_SHIFT;
    const u32 bytes_log2 = static_cast<u32>(std::countr_zero(BytesPerBlock(info.format)));
    const u32 layer_stride =
        info.layer_stride != 0 ? info.layer_stride : VideoCommon::CalculateLayerStride(info);
    VkDeviceSize host = linear_offset;
    for (const VideoCommon::SwizzleParameters& swizzle : VideoCommon::FullUploadSwizzles(info)) {
        const u32 stride_alignment =
            VideoCommon::CalculateSwizzleStrideAlignment(info, swizzle.level);
        const u32 stride = Common::AlignUpLog2(swizzle.num_tiles.width, stride_alignment)
                           << bytes_log2;
        const u32 x_shift = GOB_SIZE_SHIFT + swizzle.block.height;
        const BlockLinearCopyPass::Level level{
            .blocks_x = swizzle.num_tiles.width,
            .blocks_y = swizzle.num_tiles.height,
            .row_blocks = swizzle.num_tiles.width,
            .bytes_per_block_log2 = bytes_log2,
            .block_size = Common::DivCeilLog2(stride, GOB_SIZE_X_SHIFT) << x_shift,
            .x_shift = x_shift,
            .block_height = swizzle.block.height,
            .block_height_mask = (1U << swizzle.block.height) - 1,
            .native_tiling = native_tiling,
        };
        const VkDeviceSize layer_bytes =
            (VkDeviceSize{swizzle.num_tiles.width} * swizzle.num_tiles.height) << bytes_log2;
        for (s32 layer = 0; layer < info.resources.layers; ++layer) {
            const VkDeviceSize at =
                VkDeviceSize{static_cast<u32>(layer)} * layer_stride + swizzle.buffer_offset;
            bl_copy_pass->Copy(linear, host, layer_bytes, guest, guest_offset + at,
                               guest_size - at, level, to_guest);
            host += layer_bytes;
        }
    }
}

bool TextureCacheRuntime::XferImageToGuest(Image& image, VkBuffer guest,
                                           VkDeviceSize guest_offset, bool native_tiling) {
    if (!XferSupports(image)) {
        return false;
    }
    const ImageInfo& info = image.info;
    const auto copies = XferCopies(info);
    if (info.type == ImageType::Linear) {
        image.DownloadMemory(guest, guest_offset, copies);
        return true;
    }
    const StagingBufferRef linear =
        staging_buffer_pool.Request(image.unswizzled_size_bytes + 16, MemoryUsage::DeviceLocal);
    const VkDeviceSize linear_offset = Common::AlignUp(linear.offset, VkDeviceSize{16});
    image.DownloadMemory(linear.buffer, linear_offset, copies);
    XferLayout(info, linear.buffer, linear_offset, guest, guest_offset, image.guest_size_bytes,
               native_tiling, true);
    return true;
}

bool TextureCacheRuntime::XferGuestToImage(Image& image, VkBuffer guest,
                                           VkDeviceSize guest_offset, bool native_tiling) {
    if (!XferSupports(image)) {
        return false;
    }
    const ImageInfo& info = image.info;
    const auto copies = XferCopies(info);
    if (info.type == ImageType::Linear) {
        image.UploadMemory(guest, guest_offset, copies);
        return true;
    }
    const StagingBufferRef linear =
        staging_buffer_pool.Request(image.unswizzled_size_bytes + 16, MemoryUsage::DeviceLocal);
    const VkDeviceSize linear_offset = Common::AlignUp(linear.offset, VkDeviceSize{16});
    XferLayout(info, linear.buffer, linear_offset, guest, guest_offset, image.guest_size_bytes,
               native_tiling, false);
    image.UploadMemory(linear.buffer, linear_offset, copies);
    return true;
}

void TextureCacheRuntime::AccelerateImageUpload(
    Image& image, const StagingBufferRef& map,
    std::span<const VideoCommon::SwizzleParameters> swizzles,
    u32 z_start, u32 z_count) {

    if (IsPixelFormatASTC(image.info.format)) {
        if (bc_encoder_pass && WillUseGpuBcnTranscode(device, image.info)) {
            return TranscodeAstcToBcn(image, map, swizzles);
        }
        return astc_decoder_pass->Assemble(image, map, swizzles);
    }

    if (!Settings::values.gpu_unswizzle_enabled.GetValue() || !bl3d_unswizzle_pass) {
        if (IsPixelFormatBCn(image.info.format) && image.info.type == ImageType::e3D) {
            ASSERT(false && "GPU unswizzle is disabled for BCn 3D texture");
        }
        ASSERT(false);
        return;
    }

    if (bl3d_unswizzle_pass && IsPixelFormatBCn(image.info.format) && image.info.type == ImageType::e3D && image.info.resources.levels == 1 && image.info.resources.layers == 1) {
        return bl3d_unswizzle_pass->Unswizzle(image, map, swizzles, z_start, z_count);
    }

    ASSERT(false);
}

void TextureCacheRuntime::AccelerateImageUploadLayers(
    Image& image, const StagingBufferRef& map,
    std::span<const VideoCommon::SwizzleParameters> swizzles, std::span<const u32> layers) {
    astc_decoder_pass->AssembleLayers(image, map, swizzles, layers);
}

void TextureCacheRuntime::TranscodeAstcToBcn(
    Image& image, const StagingBufferRef& map,
    std::span<const VideoCommon::SwizzleParameters> swizzles) {
    const ImageInfo& info = image.info;
    // The host image may hold only the guest levels from host_level_offset on (TrimmedHostInfo):
    // the staging data and swizzles then start at that level, and host level 0 is that level.
    const u32 skip = image.host_level_offset;
    const u32 width = (std::max)(info.size.width >> skip, 1U);
    const u32 height = (std::max)(info.size.height >> skip, 1U);
    const u32 levels = static_cast<u32>(info.resources.levels) - skip;
    const u32 layers = static_cast<u32>(info.resources.layers);
    constexpr VkFormat DecodeFormat = VK_FORMAT_A8B8G8R8_UNORM_PACK32;
    // The decode image lives only until the encode ran. Sub-allocated, not dedicated: streaming
    // worlds transcode ~100 textures a second, and a vkAllocateMemory plus a vkFreeMemory for each
    // took several percent of the GPU thread. VMA still gives large ones their own block.
    PendingTranscode pending{
        .tick = 0,
        .image = memory_allocator.CreateImage(VkImageCreateInfo{
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = DecodeFormat,
            .extent = {width, height, 1},
            .mipLevels = levels,
            .arrayLayers = layers,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_STORAGE_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        }),
        .views = {},
    };
    for (u32 level = 0; level < levels; ++level) {
        pending.views.push_back(
            MakeStorageView(device.GetLogical(), level, *pending.image, DecodeFormat));
    }
    astc_decoder_pass->AssembleInto(
        info, skip, image.guest_size_bytes,
        ASTCDecoderPass::Target{
            .image = *pending.image,
            .aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT,
            .initialized = false,
            .level_view = [&pending](s32 level) { return *pending.views[level]; },
            .wait = false,
        },
        map, swizzles);

    // Encode every level into one buffer, then copy it into the image.
    const bool bc3 = !IsOpaqueBc1Astc(device, info) &&
                     Settings::GetAstcRecompression() != Settings::AstcRecompression::Bc1;
    const u64 block_bytes = bc3 ? 16 : 8;
    boost::container::small_vector<VideoCommon::BufferImageCopy, 16> copies;
    u64 total = 0;
    for (u32 level = 0; level < levels; ++level) {
        const u32 level_width = (std::max)(width >> level, 1U);
        const u32 level_height = (std::max)(height >> level, 1U);
        const u32 blocks_x = Common::DivCeil(level_width, 4U);
        const u32 blocks_y = Common::DivCeil(level_height, 4U);
        const u64 size = u64{blocks_x} * blocks_y * layers * block_bytes;
        copies.push_back({
            .buffer_offset = total,
            .buffer_size = size,
            .buffer_row_length = blocks_x * 4,
            .buffer_image_height = blocks_y * 4,
            .image_subresource{
                .base_level = static_cast<s32>(level),
                .base_layer = 0,
                .num_layers = static_cast<s32>(layers),
            },
            .image_offset{0, 0, 0},
            .image_extent{level_width, level_height, 1},
        });
        total += size;
    }
    const auto output = staging_buffer_pool.Request(total, MemoryUsage::DeviceLocal);
    for (u32 level = 0; level < levels; ++level) {
        bc_encoder_pass->Encode(*pending.views[level], copies[level].image_extent.width,
                                copies[level].image_extent.height, layers, bc3, output.buffer,
                                output.offset, total, copies[level].buffer_offset);
    }
    scheduler.Record([](vk::CommandBuffer cmdbuf) {
        const VkMemoryBarrier barrier{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, barrier);
    });
    image.UploadMemory(output.buffer, output.offset, copies);
    pending.tick = scheduler.CurrentTick();
    pending_transcodes.push_back(std::move(pending));
}

bool TextureCacheRuntime::ClearImageToZero(Image& image) {
    const VideoCore::Surface::PixelFormat format = image.info.format;
    const u32 block_width = VideoCore::Surface::DefaultBlockWidth(format);
    const u32 block_height = VideoCore::Surface::DefaultBlockHeight(format);
    const bool compressed = block_width != 1 || block_height != 1;
    const VkImageAspectFlags aspect = image.AspectMask();
    const bool depth_stencil =
        (aspect & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0;
    if ((aspect != VK_IMAGE_ASPECT_COLOR_BIT && !depth_stencil) || image.info.num_samples != 1 ||
        (compressed && (image.info.type != ImageType::e2D ||
                        True(image.flags & VideoCommon::ImageFlagBits::TrimmedLevels))) ||
        True(image.flags & (VideoCommon::ImageFlagBits::Converted |
                            VideoCommon::ImageFlagBits::AcceleratedUpload |
                            VideoCommon::ImageFlagBits::Rescaled))) {
        return false;
    }
    const VkFormat host_format =
        MaxwellToVK::SurfaceFormat(device, FormatType::Optimal, true, format).format;
    if (!device.IsFormatSupported(host_format, VK_FORMAT_FEATURE_TRANSFER_DST_BIT,
                                  FormatType::Optimal)) {
        return false;
    }
    if (compressed) {
        // vkCmdClearColorImage can't write block-compressed formats: copy zero blocks from a
        // zeroed buffer (the host keeps them as the guest stores them, so these are the bytes an
        // upload of zero pages writes). Copies of at most the buffer's size, by block rows.
        constexpr VkDeviceSize ZeroBufferSize = 16U << 20;
        const u32 block_bytes = VideoCore::Surface::BytesPerBlock(format);
        if (u64{Common::DivCeil(image.info.size.width, block_width)} * block_bytes >
            ZeroBufferSize) {
            return false;
        }
        std::vector<VideoCommon::BufferImageCopy> copies;
        for (s32 level = 0; level < image.info.resources.levels; ++level) {
            const u32 width = (std::max)(image.info.size.width >> level, 1U);
            const u32 height = (std::max)(image.info.size.height >> level, 1U);
            const u32 block_rows = Common::DivCeil(height, block_height);
            const u32 rows_per_copy = static_cast<u32>(
                ZeroBufferSize / (u64{Common::DivCeil(width, block_width)} * block_bytes));
            for (s32 layer = 0; layer < image.info.resources.layers; ++layer) {
                for (u32 row = 0; row < block_rows; row += rows_per_copy) {
                    const u32 y = row * block_height;
                    copies.push_back(VideoCommon::BufferImageCopy{
                        .buffer_offset = 0,
                        .buffer_size = 0, // nothing read from guest memory: not an upload
                        .buffer_row_length = 0,
                        .buffer_image_height = 0,
                        .image_subresource = {.base_level = level, .base_layer = layer, .num_layers = 1},
                        .image_offset = {0, static_cast<s32>(y), 0},
                        .image_extent = {width, (std::min)(rows_per_copy * block_height, height - y), 1},
                    });
                }
            }
        }
        if (!zero_buffer) {
            zero_buffer = memory_allocator.CreateBuffer(
                VkBufferCreateInfo{
                    .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .size = ZeroBufferSize,
                    .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                    .queueFamilyIndexCount = 0,
                    .pQueueFamilyIndices = nullptr,
                },
                MemoryUsage::DeviceLocal);
            scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Clear);
            scheduler.Record([buffer = *zero_buffer](vk::CommandBuffer cmdbuf) {
                cmdbuf.FillBuffer(buffer, 0, VK_WHOLE_SIZE, 0);
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       0,
                                       VkMemoryBarrier{
                                           .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                           .pNext = nullptr,
                                           .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                                           .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                                       });
            });
        }
        image.UploadMemory(*zero_buffer, 0, copies);
        return true;
    }
    const bool initialized = image.ExchangeInitialization();
    const VkImageSubresourceRange range{
        .aspectMask = depth_stencil ? aspect : VkImageAspectFlags{VK_IMAGE_ASPECT_COLOR_BIT},
        .baseMipLevel = 0,
        .levelCount = VK_REMAINING_MIP_LEVELS,
        .baseArrayLayer = 0,
        .layerCount = VK_REMAINING_ARRAY_LAYERS,
    };
    const VkImageMemoryBarrier before{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = initialized ? VkAccessFlags{VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT}
                                     : VkAccessFlags{VK_ACCESS_NONE},
        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = initialized ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image.Handle(),
        .subresourceRange = range,
    };
    VkImageMemoryBarrier after = before;
    after.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    after.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    after.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    VideoCommon::Nx2Perf::BreakSite nx2_site{VideoCommon::Nx2Perf::Counter::SiteTexLayout};
    scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Clear);
    scheduler.Record([before, after, range, depth_stencil](vk::CommandBuffer cmdbuf) {
        cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE | VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_TRANSFER_BIT, 0, before);
        if (depth_stencil) {
            cmdbuf.ClearDepthStencilImage(before.image, VK_IMAGE_LAYOUT_GENERAL,
                                          VkClearDepthStencilValue{}, range);
        } else {
            cmdbuf.ClearColorImage(before.image, VK_IMAGE_LAYOUT_GENERAL, VkClearColorValue{},
                                   range);
        }
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                               vk::PIPELINE_STAGE_GRAPHICS_COMPUTE | VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, after);
    });
    return true;
}

bool TextureCacheRuntime::CanZeroOnLoad(const Framebuffer& framebuffer, const Image& image,
                                        size_t index) const {
    const VkExtent2D area = framebuffer.RenderArea();
    if (image.info.num_samples != 1 || True(image.flags & VideoCommon::ImageFlagBits::Rescaled) ||
        area.width < image.info.size.width || area.height < image.info.size.height) {
        return false;
    }
    return index < NUM_RT ? framebuffer.HasAspectColorBit(index)
                          : framebuffer.HasAspectDepthBit() || framebuffer.HasAspectStencilBit();
}

u32 TextureCacheRuntime::ZeroOnLoad(const Framebuffer& framebuffer,
                                    const std::array<Image*, NUM_RT + 1>& images) {
    u32 mask = 0;
    for (size_t index = 0; index < images.size(); ++index) {
        mask |= images[index] != nullptr ? 1U << index : 0U;
    }
    if (mask == 0) {
        return 0;
    }
    // A clear is deferred only while no pass is active: one that is belongs to other targets
    // (these images were not bound yet). Ended once, before the first clear is parked: ending it
    // later would realize that clear in a pass of its own.
    if (scheduler.IsRenderPassActive()) {
        scheduler.RequestOutsideRenderPassOperationContext(
            VideoCommon::Nx2Perf::BreakReason::AttachmentChange);
    }
    for (size_t index = 0; index < images.size(); ++index) {
        if (((mask >> index) & 1) == 0) {
            continue;
        }
        Image& image = *images[index];
        if (!image.ExchangeInitialization()) {
            // A new image's first layout (as TransitionImageLayout, which would end a pass).
            const VkImageMemoryBarrier barrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_NONE,
                .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = image.Handle(),
                .subresourceRange{
                    .aspectMask = image.AspectMask(),
                    .baseMipLevel = 0,
                    .levelCount = VK_REMAINING_MIP_LEVELS,
                    .baseArrayLayer = 0,
                    .layerCount = VK_REMAINING_ARRAY_LAYERS,
                },
            };
            scheduler.Record([barrier](vk::CommandBuffer cmdbuf) {
                cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE,
                                       vk::PIPELINE_STAGE_GRAPHICS_COMPUTE, 0, barrier);
            });
        }
        const bool deferred =
            index < NUM_RT
                ? scheduler.DeferColorClear(&framebuffer, static_cast<u32>(index), VkClearValue{})
                : scheduler.DeferDepthStencilClear(&framebuffer, VkClearValue{});
        if (!deferred) {
            mask &= ~(1U << index);
        }
    }
    return mask;
}

void TextureCacheRuntime::TransitionImageLayout(Image& image) {
    if (!image.ExchangeInitialization()) {
        VkImageMemoryBarrier barrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_NONE,
            .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image.Handle(),
            .subresourceRange{
                .aspectMask = image.AspectMask(),
                .baseMipLevel = 0,
                .levelCount = VK_REMAINING_MIP_LEVELS,
                .baseArrayLayer = 0,
                .layerCount = VK_REMAINING_ARRAY_LAYERS,
            },
        };
        VideoCommon::Nx2Perf::BreakSite nx2_site{VideoCommon::Nx2Perf::Counter::SiteTexLayout};
        scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Texture);
        scheduler.Record([barrier](vk::CommandBuffer cmdbuf) {
            cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE,
                                   vk::PIPELINE_STAGE_GRAPHICS_COMPUTE, 0, barrier);
        });
    }
}

} // namespace Vulkan
