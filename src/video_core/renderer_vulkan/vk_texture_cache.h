// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <deque>
#include <algorithm>
#include <array>
#include <span>

#include "video_core/texture_cache/texture_cache_base.h"

#include "shader_recompiler/shader_info.h"
#include "video_core/nx2_coh_book.h"
#include "video_core/renderer_vulkan/vk_compute_pass.h"
#include "video_core/renderer_vulkan/vk_move.h"
#include "video_core/renderer_vulkan/vk_book_looks.h"
#include "video_core/renderer_vulkan/vk_book_merge.h"
#include "video_core/renderer_vulkan/vk_book_saves.h"
#include "video_core/renderer_vulkan/vk_move_diag.h"
#include "video_core/renderer_vulkan/vk_render_pass_cache.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/texture_cache/image_view_base.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Settings {
struct ResolutionScalingInfo;
}

namespace Vulkan {

using Common::SlotVector;
using VideoCommon::ImageId;
using VideoCommon::NUM_RT;
using VideoCommon::Region2D;
using VideoCore::Surface::PixelFormat;

class BlitImageHelper;
class DescriptorPool;
class Device;
class Image;
class ImageView;
class Framebuffer;
class RenderPassCache;
class StagingBufferPool;
class Scheduler;

class TextureCacheRuntime {
public:
    explicit TextureCacheRuntime(const Device& device_, Scheduler& scheduler_,
                                 MemoryAllocator& memory_allocator_,
                                 StagingBufferPool& staging_buffer_pool_,
                                 BlitImageHelper& blit_image_helper_,
                                 RenderPassCache& render_pass_cache_,
                                 DescriptorPool& descriptor_pool,
                                 ComputePassDescriptorQueue& compute_pass_descriptor_queue);

    [[nodiscard]] bool Finish();

    /// The command buffer being recorded, and a wait until the GPU has passed one: that one is submitted first.
    [[nodiscard]] u64 CurrentTick() const noexcept;
    [[nodiscard]] bool Wait(u64 tick);

    StagingBufferRef UploadStagingBuffer(size_t size, bool deferred = false);

    StagingBufferRef DownloadStagingBuffer(size_t size, bool deferred = false);

    /// StagingBufferPool::Reserve and Budget (the staging budget), for the texture cache.
    bool ReserveStaging(size_t size, bool may_flush);
    [[nodiscard]] u64 StagingBudget() const noexcept;

    /// Scheduler::OpenRecordWindow and CloseRecordWindow, for the texture cache (StagingWindow).
    void OpenRecordWindow();
    void CloseRecordWindow();

    void FreeDeferredStagingBuffer(StagingBufferRef& ref);

    void TickFrame();

    void FlushDeferredClear();

    u64 GetDeviceLocalMemory() const;

    u64 GetDeviceMemoryUsage() const;

    u64 GetDeviceMemoryBudget() const;

    u64 GetDeviceMemoryCeiling() const;

    bool CanReportMemoryUsage() const;

    /// The largest width and height a scaled image may take: the device's 2D image and
    /// framebuffer limits (16384 on KosmicKrisp).
    u32 GetMaxScaledExtent() const noexcept;

    /// VMA's statistics and the sparse binds since the last call (every 600 frames).
    void LogMemoryStatistics();

    /// Driver usage, budget, VMA block and allocation bytes over all heaps (memory census).
    void ReadMemCensusHeaps(u64& usage, u64& budget, u64& blocks, u64& allocated,
                            u64& heap_size) const;
    /// VMA per memory type (memory census detail lines).
    [[nodiscard]] std::string ReadMemCensusVmaTypes() const;

    /// What Image::BindLayers did: per 600 frames (binds, fence waits) and per run (cap hits).
    struct SparseBindStats {
        u64 bind_calls{};      ///< vkQueueBindSparse calls
        u64 fence_wait_ns{};   ///< Waiting for their fences
        u64 max_fence_wait_ns{};
        u64 cap_hits{};        ///< Per run: BindLayers calls that left layers out over the cap
        u64 cap_layers{};      ///< Per run: layers those left without memory
    };
    SparseBindStats sparse_bind_stats;

    /// Memory profile, array and texture trim: an image at `gpu_addr` keeps all its mip levels
    /// from now on, because it does not stand alone there or is used for more than sampling
    /// (TextureCache::ReplaceTrimmedOverlaps, KeepJoinedUntrimmed, SamplingOnly). False when an
    /// image of this shape there would not be trimmed anyway.
    bool KeepUntrimmed(const VideoCommon::ImageInfo& info, GPUVAddr gpu_addr) noexcept;
    [[nodiscard]] bool IsKeptUntrimmed(GPUVAddr gpu_addr) const noexcept;
    /// An image is made at `gpu_addr` for something other than sampling (a render target, a
    /// copy's surface): a single-layer texture there is not given memory by tile, now or later
    /// (a GPU write would bind all of it and upload it first).
    void KeepWholePool(const VideoCommon::ImageInfo& info, GPUVAddr gpu_addr) noexcept;
    /// Memory census: why a large sampled texture keeps all its levels, as the Low profile's
    /// rules see it (whatever the profile is): 0 none (it would be trimmed), 1 its shape (not a
    /// 2D colour texture with mip levels), 2 a format the host decodes, 3 a resolution scale is
    /// on, 4 it lies in a sparse region, 5 its address is kept whole (another use or image was
    /// made over it), 6 under 4096 texels on the longer side.
    [[nodiscard]] u8 TrimSkipReason(const VideoCommon::ImageInfo& info,
                                    GPUVAddr gpu_addr) const noexcept;
    /// Their guest addresses (MKW's streamed textures: hundreds in a session, looked up at
    /// every image creation)
    std::unordered_set<GPUVAddr> untrimmed_arrays;

    /// Sparse tile memory taken out of use by an unbind recorded in `tick`: freed once that
    /// tick's work is done (TickFrame).
    void RetireSparseMemory(u64 tick, VmaAllocation allocation);
    [[gnu::noinline]] void FreeRetiredSparseMemory();
    [[gnu::noinline]] void TestFault();
    std::vector<std::pair<u64, VmaAllocation>> retired_sparse_memory;
    ~TextureCacheRuntime();

    /// True when ASTC is re-compressed to BC3 and opaque images may use BC1 instead.
    bool UseOpaqueAstcFormat() const;

    bool CanDownloadMsaa(const VideoCommon::ImageInfo& info) const;

    [[nodiscard]] VkImage AcquireMsaaScratchImage(const VkImageCreateInfo& image_ci);

    void ReleaseMsaaScratchImage(VkImage image);

    void BlitImage(Framebuffer* dst_framebuffer, ImageView& dst, ImageView& src,
                   const Region2D& dst_region, const Region2D& src_region,
                   Tegra::Engines::Fermi2D::Filter filter,
                   Tegra::Engines::Fermi2D::Operation operation);

    void CopyImage(Image& dst, Image& src, std::span<const VideoCommon::ImageCopy> copies);

    void CopyImageMSAA(Image& dst, Image& src, std::span<const VideoCommon::ImageCopy> copies);

    bool ShouldReinterpret(Image& dst, Image& src);

    void ReinterpretImage(Image& dst, Image& src, std::span<const VideoCommon::ImageCopy> copies);

    void ConvertImage(Framebuffer* dst, ImageView& dst_view, ImageView& src_view);

    bool CanAccelerateImageUpload(Image&) const noexcept {
        return false;
    }

    bool CanUploadMSAA() const noexcept {
        return true;
    }

    void AccelerateImageUpload(Image&, const StagingBufferRef&,
                               std::span<const VideoCommon::SwizzleParameters>,
                               u32 z_start, u32 z_count);

    /// Decodes only `layers` of an ASTC array; the staging buffer holds those layers in order.
    void AccelerateImageUploadLayers(Image&, const StagingBufferRef&,
                                     std::span<const VideoCommon::SwizzleParameters>,
                                     std::span<const u32> layers);

    void InsertUploadMemoryBarrier() {}

    void TransitionImageLayout(Image& image);

    /// Clears every level and layer of a color image to zero instead of uploading guest memory
    /// that reads zero (block-compressed formats: copied from a zero buffer). False (nothing
    /// recorded) for images whose host bytes aren't the guest's or formats it can't write.
    bool ClearImageToZero(Image& image);

    /// Whether the load op of `framebuffer`'s render pass can zero all of the single-level,
    /// single-layer `image`, its colour target `index` (NUM_RT: the depth/stencil target): the
    /// render area covers it. Records nothing.
    [[nodiscard]] bool CanZeroOnLoad(const Framebuffer& framebuffer, const Image& image,
                                     size_t index) const;

    /// Zeroes the images (CanZeroOnLoad; images[i] is target i, null: none) through the load ops
    /// of `framebuffer`'s next render pass: deferred clears, realized before anything else is
    /// recorded. Returns the mask of the targets taken.
    u32 ZeroOnLoad(const Framebuffer& framebuffer, const std::array<Image*, NUM_RT + 1>& images);

    bool HasBrokenTextureViewFormats() const noexcept {
        // No known Vulkan driver has broken image views
        return false;
    }

    bool HasNativeBgr() const noexcept {
        // All known Vulkan drivers can natively handle BGR textures
        return true;
    }

    /// A5B5G5R1 where the host lacks it: no other format has its one bit lowest, and creating the
    /// image crashes the driver (KosmicKrisp leaves the format out for its border colours).
    bool LacksFormat(VideoCore::Surface::PixelFormat format) const {
        return format == VideoCore::Surface::PixelFormat::A5B5G5R1_UNORM &&
               !device.IsFormatSupported(VK_FORMAT_R5G5B5A1_UNORM_PACK16,
                                         VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT, FormatType::Optimal);
    }

    [[nodiscard]] VkBuffer GetTemporaryBuffer(size_t needed_size);

    struct ResolveShadow {
        vk::Image image;
        vk::ImageView view;
        VkFormat format = VK_FORMAT_UNDEFINED;
        VkExtent2D extent{};
        u32 layers = 0;
        VkImageAspectFlags aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
        bool up_to_date = false;
    };

    [[nodiscard]] VkImageView GetOrCreateResolveShadow(VkImage msaa_image, VkFormat format,
                                                       VkExtent2D extent, u32 layers,
                                                       VkImageAspectFlags aspect_mask);

    [[nodiscard]] const ResolveShadow* GetValidResolveShadow(VkImage msaa_image) const;

    /// The resolve shadow image of `msaa_image` right now (VK_NULL_HANDLE: none)
    [[nodiscard]] VkImage ResolveShadowImage(VkImage msaa_image) const;

    void InvalidateResolveShadow(VkImage msaa_image);

    void MarkResolveShadowUpToDate(VkImage msaa_image);

    void EraseResolveShadow(VkImage msaa_image);

    std::span<const VkFormat> ViewFormats(PixelFormat format) {
        return view_formats[static_cast<std::size_t>(format)];
    }

    /// A draw samples the depth/stencil attachment: ends the pass if it may have written one of
    /// the sampled `parts` (Scheduler::DS_PART bits).
    void BarrierFeedbackLoop(u32 parts);
    /// Whether CheckFeedbackLoop asks for sampled colour targets too: unless EDEN_NX2_COLOR_FEEDBACK=0, and to count in every DIAG boot.
    [[nodiscard]] static bool AsksColorFeedback() noexcept {
#ifdef NX2_COH_DIAG
        return true;
#else
        return EndsAtColorFeedback();
#endif
    }
    [[nodiscard]] static bool EndsAtColorFeedback() noexcept;
    /// A draw samples a level and layer that is a colour target of its own pass (`target`): ends the pass if that wrote colour, or records a parked clear, so that the
    /// draw reads what was drawn. On a tile based GPU the texture's memory has it only after the pass. An assumption for compatibility, no documented
    /// guarantee of the console: Donkey Kong draws its movie into a texture and samples it in the next draw without any barrier between.
    /// `same_targets`: the draw before had the same targets (else its pass ends in any case; for the count only).
    void ColorFeedback(const VideoCommon::ImageViewBase& target, u64 picture, bool same_targets);
#ifdef NX2_COH_DIAG
    struct ColorFeedbackSeen { u64 draws, written, barrier; };
    std::map<std::tuple<u32, u32, u32>, ColorFeedbackSeen> color_feedback_seen; ///< By width, height, format of the target
    u64 color_feedback_named{}, color_feedback_picture{};
#endif
    /// Whether BarrierFeedbackLoop's answer depends on `parts`: the pass wrote only one of the two.
    [[nodiscard]] bool FeedbackNeedsParts() const;
    /// The part a view of a depth/stencil image samples.
    [[nodiscard]] static u32 FeedbackPart(const ImageView& view);

#ifdef NX2_COH_DIAG
    /// DIAG (Scheduler::DiagOn): what the feedback attribution and fragment-barrier windows see.
    bool DiagOn() const;
    /// This draw's views: reads of the current targets (1 colour, 2 depth/stencil) and the
    /// aspects of the depth/stencil target its feedback views sample (for BarrierFeedbackLoop).
    void DiagDrawReads(u32 reads, u32 feedback_aspect);
    u32 diag_feedback_aspect = 0;
    /// The parts of its depth/stencil target the draw being prepared samples (every DIAG boot).
    u32 diag_feedback_parts = 0;
#endif

    bool IsFormatDitherable(VideoCore::Surface::PixelFormat format);
    bool IsFormatScalable(VideoCore::Surface::PixelFormat format);

    VkFormat GetSupportedFormat(VkFormat requested_format, VkFormatFeatureFlags required_features) const;

    const Device& device;
    Scheduler& scheduler;
    MemoryAllocator& memory_allocator;
    StagingBufferPool& staging_buffer_pool;
    BlitImageHelper& blit_image_helper;
    RenderPassCache& render_pass_cache;
    std::optional<ASTCDecoderPass> astc_decoder_pass;
    std::optional<BcEncoderPass> bc_encoder_pass;

    /// ASTC decoded on the GPU and re-compressed to BC1/BC3 there (accelerate_astc=Gpu with
    /// astc_recompression=Bc1/Bc3): decode into a temporary RGBA8 image, encode, copy.
    void TranscodeAstcToBcn(Image& image, const StagingBufferRef& map,
                            std::span<const VideoCommon::SwizzleParameters> swizzles);

    /// Temporary decode images, freed once the GPU is past `tick`.
    struct PendingTranscode {
        u64 tick;
        vk::Image image;
        std::vector<vk::ImageView> views;
    };
    std::deque<PendingTranscode> pending_transcodes;

    std::optional<BlockLinearUnswizzle3DPass> bl3d_unswizzle_pass;
    const Settings::ResolutionScalingInfo& resolution;
    /// Bytes from one image to another, for whoever keeps the book of guest memory.
    Mover mover{device, scheduler, memory_allocator, resolution};
    std::unique_ptr<MoveDiag> move_diag; ///< EDEN_NX2_MOVE=test
    std::unique_ptr<BookLooks> book_looks;
    std::unique_ptr<BookOpLooks> book_op_looks;
    std::unique_ptr<BookSaves> book_saves;
    std::unique_ptr<BookMerge> book_merge;
    std::array<std::vector<VkFormat>, VideoCore::Surface::MaxPixelFormat> view_formats;

    static constexpr size_t indexing_slots = 8 * sizeof(size_t);
    std::array<vk::Buffer, indexing_slots> buffers{};
    vk::Buffer zero_buffer; ///< Zeros ClearImageToZero copies into block-compressed images
    struct MsaaScratchKey {
        VkFormat format;
        VkImageType type;
        u32 width;
        u32 height;
        u32 depth;
        u32 levels;
        u32 layers;
        VkImageUsageFlags usage;
        VkImageCreateFlags flags;

        bool operator==(const MsaaScratchKey&) const noexcept = default;
    };

    struct MsaaScratchImage {
        MsaaScratchKey key;
        vk::Image image;
        u64 tick;
        u32 unused_frames;
    };

    std::vector<MsaaScratchImage> msaa_scratch_images;
    ::Common::unordered_map<VkImage, ResolveShadow> resolve_shadows;
    std::vector<std::pair<u64, ResolveShadow>> pending_resolve_shadows;
};

class Framebuffer {
public:
    explicit Framebuffer(TextureCacheRuntime& runtime, std::span<ImageView*, NUM_RT> color_buffers,
                         ImageView* depth_buffer, const VideoCommon::RenderTargets& key);

    explicit Framebuffer(TextureCacheRuntime& runtime, ImageView* color_buffer,
                         ImageView* depth_buffer, VkExtent2D extent, bool is_rescaled);

    ~Framebuffer();

    Framebuffer(const Framebuffer&) = delete;
    Framebuffer& operator=(const Framebuffer&) = delete;

    Framebuffer(Framebuffer&&) = default;
    Framebuffer& operator=(Framebuffer&&) = default;

    void CreateFramebuffer(TextureCacheRuntime& runtime,
                           std::span<ImageView*, NUM_RT> color_buffers, ImageView* depth_buffer,
                           bool is_rescaled = false);

    [[nodiscard]] VkFramebuffer Handle() const noexcept {
        return *framebuffer;
    }

    [[nodiscard]] VkRenderPass RenderPass() const noexcept {
        return renderpass;
    }

    [[nodiscard]] const RenderPassKey& RenderPassKeyBase() const noexcept {
        return render_pass_key;
    }

    [[nodiscard]] VkRenderPass RenderPassVariant(u32 color_clear_mask, bool depth_stencil_clear,
                                                 u32 color_discard_mask,
                                                 bool depth_stencil_discard) const;

    [[nodiscard]] VkExtent2D RenderArea() const noexcept {
        return render_area;
    }

    /// The VkFramebuffer's layer count.
    [[nodiscard]] u32 Layers() const noexcept {
        return layers;
    }

    /// The layers of its most layered attachment: more than Layers() where they differ.
    [[nodiscard]] u32 MostLayers() const noexcept {
        return most_layers;
    }

    [[nodiscard]] VkSampleCountFlagBits Samples() const noexcept {
        return samples;
    }

    [[nodiscard]] u32 NumColorBuffers() const noexcept {
        return num_color_buffers;
    }

    [[nodiscard]] u32 NumImages() const noexcept {
        return num_images;
    }

    [[nodiscard]] const std::array<VkImage, 9>& Images() const noexcept {
        return images;
    }

    [[nodiscard]] const std::array<VkImageSubresourceRange, 9>& ImageRanges() const noexcept {
        return image_ranges;
    }

    [[nodiscard]] bool HasAspectColorBit(size_t index) const noexcept {
        return (image_ranges.at(rt_map[index]).aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) != 0;
    }

    [[nodiscard]] bool HasAspectDepthBit() const noexcept {
        return has_depth;
    }

    [[nodiscard]] bool HasAspectStencilBit() const noexcept {
        return has_stencil;
    }

    [[nodiscard]] bool IsRescaled() const noexcept {
        return is_rescaled;
    }

    [[nodiscard]] bool DiscardsMsaaColor() const noexcept {
        return discard_msaa_color;
    }

    [[nodiscard]] bool DiscardsMsaaDepthStencil() const noexcept {
        return discard_msaa_depth_stencil;
    }

    /// Records that a render pass has begun, so its resolve attachments will hold valid contents
    /// once it ends.
    void MarkResolveShadowsUpToDate() const;

    /// The resolve shadow images the pass writes (EDEN_NX2_DEP_EDGES: they are not in Images())
    [[nodiscard]] std::span<const VkImage> ResolveShadowWrites() const noexcept {
        return {resolve_shadow_written.data(), num_resolve_shadows};
    }

private:
    static constexpr size_t NUM_MEMOIZED_RENDER_PASS_VARIANTS = 8;

    vk::Framebuffer framebuffer;
    VkRenderPass renderpass{};
    VkExtent2D render_area{};
    u32 layers = 1;
    u32 most_layers = 1;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    u32 num_color_buffers = 0;
    u32 num_images = 0;
    std::array<VkImage, 9> images{};
    std::array<VkImageSubresourceRange, 9> image_ranges{};
    std::array<size_t, NUM_RT> rt_map{};
    bool has_depth{};
    bool has_stencil{};
    bool is_rescaled{};
    std::array<VkImage, 9> resolve_shadow_images{};
    /// The shadow images themselves, as created for this framebuffer
    std::array<VkImage, 9> resolve_shadow_written{};
    u32 num_resolve_shadows = 0;
    TextureCacheRuntime* runtime_ptr{nullptr};
    RenderPassKey render_pass_key{};
    RenderPassCache* render_pass_cache{nullptr};
    bool discard_msaa_color{};
    bool discard_msaa_depth_stencil{};
    mutable std::array<u32, NUM_MEMOIZED_RENDER_PASS_VARIANTS> variant_keys{};
    mutable std::array<VkRenderPass, NUM_MEMOIZED_RENDER_PASS_VARIANTS> variant_render_passes{};
    mutable u32 num_memoized_variants{};
};

class Image : public VideoCommon::ImageBase {
public:
    VideoCommon::CohBook::View book_view; ///< Borrowed until the book ends this entry's full name
    explicit Image(TextureCacheRuntime&, const VideoCommon::ImageInfo& info, GPUVAddr gpu_addr,
                   VAddr cpu_addr);
    explicit Image(const VideoCommon::NullImageParams&);

    ~Image();

    Image(const Image&) = delete;
    Image& operator=(const Image&) = delete;

    Image(Image&&) = default;
    Image& operator=(Image&&) = default;

    void UploadMemory(VkBuffer buffer, VkDeviceSize offset,
                      std::span<const VideoCommon::BufferImageCopy> copies);

    void UploadMemory(const StagingBufferRef& map,
                      std::span<const VideoCommon::BufferImageCopy> copies);

    void DownloadMemory(VkBuffer buffer, size_t offset,
                        std::span<const VideoCommon::BufferImageCopy> copies);

    void DownloadMemory(std::span<VkBuffer> buffers, std::span<size_t> offsets,
                        std::span<const VideoCommon::BufferImageCopy> copies);

    void DownloadMemory(const StagingBufferRef& map,
                        std::span<const VideoCommon::BufferImageCopy> copies);

    void AllocateComputeUnswizzleImage();

    [[nodiscard]] VkImage Handle() const noexcept {
        return *(this->*current_image);
    }
    /// Its other host image, if it has two (scaled and not): not the one in use.
    [[nodiscard]] VkImage OtherHandle() const noexcept {
        return !scaled_image ? VkImage{} : current_image == &Image::scaled_image ? *original_image : *scaled_image;
    }

    [[nodiscard]] VkImageAspectFlags AspectMask() const noexcept {
        return aspect_mask;
    }

    [[nodiscard]] VkImageUsageFlags UsageFlags() const noexcept {
        return (this->*current_image).UsageFlags();
    }

    /// Returns true when the image is already initialized and mark it as initialized
    [[nodiscard]] bool ExchangeInitialization() noexcept {
        return std::exchange(initialized, true);
    }
    [[nodiscard]] bool IsInitialized() const noexcept {
        return initialized;
    }

    VkImageView StorageImageView(s32 level) noexcept;

    /// A storage view of one layer of a host level (decoding only some layers of an array).
    VkImageView StorageImageLayerView(s32 level, u32 layer);

    /// SparseLayers images: gives `layers` device memory where they have none yet. Returns the
    /// layers that have memory afterwards (a cap per image can leave some out).
    std::vector<u32> BindLayers(std::span<const u32> layers);

    /// Device memory BindLayers and BindTiles have bound to the image (an unbacked image has no
    /// other).
    u64 SparseBoundBytes() const noexcept {
        return sparse_layers.bound_bytes;
    }

    /// True when BindLayers has given `layer` memory; with memory by tile, when the layer has
    /// any (its mip tail comes with its first tile; without a mip tail, a tile).
    bool SparseLayerBound(u32 layer) const noexcept {
        if (layer >= sparse_layers.layer_memory.size()) {
            return false;
        }
        const SparseTileMemory* const tiles = sparse_layers.tiles;
        return sparse_layers.layer_memory[layer] != VK_NULL_HANDLE ||
               (tiles != nullptr && tiles->layer_bound[layer] != 0);
    }

    /// Layers BindLayers has given memory (with memory by tile: SparseTileLayers).
    u64 SparseBoundLayers() const noexcept {
        return sparse_layers.layer_bytes != 0 ? sparse_layers.bound_bytes / sparse_layers.layer_bytes
                                              : 0;
    }

    /// SparseLayers images: memory is given by sparse tile, where the game maps memory
    /// (EDEN_NX2_SPARSE_TILES, default on), not by whole layer.
    bool UsesSparseTiles() const noexcept {
        return sparse_layers.tiles != nullptr;
    }

    /// With memory by tile: true when every tile of `layer` has memory (BindLayers gave it),
    /// and the layers that have any.
    bool SparseLayerWhole(u32 layer) const noexcept;
    u64 SparseTileLayers() const noexcept;

    /// With memory by tile: the pages written or remapped since the last upload, counted from the start of each
    /// layer, so that none is in two (TextureCache::NoteTileWrite).
    VideoCommon::PageSet& TileDuePages() noexcept;
    /// What was due when the last refresh that held remaps ended (TextureCache's mark of the
    /// due pages and dirty layers): nothing new is due while it still matches.
    u64& SparseHeldDue() noexcept;
    /// What was noted as due since the last refresh (TextureCache::NoteTileWrite): how many ranges, one that touches the
    /// last taken into it, and that last one.
    struct TileNotes {
        u64 count{};
        u64 begin{};
        u64 end{};
    };
    TileNotes& SparseNotes() noexcept;

    /// Gives the sparse tiles under `rects` (host levels) memory where they have none, and takes
    /// the "unmapped" mark off those that have. The binds run in command order before the
    /// uploads recorded next. False when device memory ran out (some tiles stay without).
    bool BindTiles(std::span<const VideoCommon::ImageRect> rects);

    /// Tiles share heap slots by backing (BindTilesAliased); the tile size in texels.
    bool SparseAliased() const noexcept;
    VideoCommon::Extent2D SparseTileSize() const noexcept {
        return {sparse_layers.tile_width, sparse_layers.tile_height};
    }
    /// The backing key of a tile: what the game's memory behind it is (0: nothing shareable),
    /// for tile (x, y) of a host level of a layer.
    using TileKey = std::function<u64(u32 layer, u32 level, u32 x, u32 y)>;
    /// BindTiles for an image whose tiles share memory: a tile takes the heap slot of its key,
    /// which another tile may hold already (then nothing new is allocated, and the slot's
    /// texels are those tiles' too), or a new one. A tile bound to another key's slot moves
    /// (the game mapped other memory there). `new_bytes` gets the bytes of new slots.
    /// With `left`: only onto slots that exist (no upload follows for these tiles); a tile
    /// whose key has none, or that must wait (HoldTileRemaps), is put there instead.
    bool BindTilesAliased(std::span<const VideoCommon::ImageRect> rects, const TileKey& key,
                          u64* new_bytes = nullptr,
                          std::vector<VideoCommon::ImageRect>* left = nullptr);
    /// Before BindTilesAliased, once per refresh: the tiles under `rects` that are on a slot
    /// of other memory than `key` says they show now and must stay there for the moment. A
    /// tile's mapping is changed by a queue operation that takes effect before the command
    /// buffer being recorded, and nothing orders it after earlier submissions still on the
    /// GPU: draws and uploads recorded before must not meet the new mapping (an upload of the
    /// old texels would land in the new slot, which other tiles show). So a tile moves only
    /// in the image's first refresh of a tick, and only once the GPU has finished the tick in
    /// which the change was first seen; until then it keeps its slot and texels, and the
    /// caller neither uploads into it nor drops the range (one rectangle per tile returned).
    std::vector<VideoCommon::ImageRect> HoldTileRemaps(
        std::span<const VideoCommon::ImageRect> rects, const TileKey& key);
    /// HoldTileRemaps held tiles in the tick being recorded: nothing about them can change
    /// before the next one.
    bool SparseRemapsHeld() const noexcept;
    /// The key of the slot a tile is bound to (0: private or none), and whether it has one.
    std::pair<u64, bool> SparseTileSlotKey(u32 layer, u32 level, u32 x, u32 y) const noexcept;
    /// The host level from which a layer's levels are its mip tail (no tiles there).
    u32 SparseTailLevel() const noexcept {
        return sparse_layers.tiles != nullptr ? sparse_layers.tiles->tail_lod : 0;
    }
    /// For the verifier: up to `max` pairs {layer, other layer, tile x, tile y} of host level 0
    /// tiles that are on one heap slot.
    std::vector<std::array<u32, 4>> SparseSharedPairs(size_t max) const;
    /// Tiles bound, and heap slots they take (fewer where tiles share); the bytes sharing saves.
    std::pair<u64, u64> SparseTileCounts() const noexcept;
    u64 SparseAliasSavedBytes() const noexcept;

    /// Marks the bound tiles that lie wholly inside one of `rects` as unmapped: the game shows
    /// nothing there any more. They keep their memory and texels until UnbindUnmappedTiles.
    void MarkTilesUnmapped(std::span<const VideoCommon::ImageRect> rects);

    /// Bytes of bound tiles marked unmapped.
    u64 SparseUnmappedBytes() const noexcept;

    /// Takes the memory from every tile marked unmapped (they read zero again); mip tails stay.
    /// Not before the GPU has finished the tick of the last mark (see unmapped_tick): until
    /// then nothing is unbound and the caller tries again later. Returns the bytes unbound.
    u64 UnbindUnmappedTiles();
    /// Gives back the heap slots of unbinds the GPU has finished (and a slab left empty).
    /// Returns whether some still wait.
    bool SettleTileSlots();

    /// Of the tiles under `rects`, how many have no memory (the verifier's count: 0 expected
    /// for mapped ranges).
    u64 MissingTiles(std::span<const VideoCommon::ImageRect> rects) const;

    bool IsRescaled() const noexcept;

    bool ScaleUp(bool ignore = false);

    bool ScaleDown(bool ignore = false);

    u64 allocation_tick;

    friend class BlockLinearUnswizzle3DPass;

private:
    bool BlitScaleHelper(bool scale_up);

    bool NeedsScaleHelper() const;

    Scheduler* scheduler{};
    TextureCacheRuntime* runtime{};

    /// Memory bound to the layers of a SparseLayers image. Declared before the images, so it is
    /// released after them.
    /// Memory by sparse tile (BindTiles), for the levels below the mip tail; each layer's tail
    /// gets memory of its own with the layer's first tile (SparseLayerMemory::layer_memory).
    /// On the heap, owned by SparseLayerMemory through a plain pointer: the image's constructor
    /// and destructor are profiled and keep their control flow. Heap tiles come from slabs of SlabTiles
    /// contiguous ones, so a run of tiles in a row is one bind (Metal assigns a region's heap
    /// tiles in X then Y order).
    /// Order: a bind or unbind is a queue operation issued by a recorded command, so it runs
    /// after every earlier submission was handed to the queue and before the command buffer
    /// being recorded (KosmicKrisp: kk_queue_submit issues the mapping update before the commit
    /// of what follows, and every encoder waits for the queue's mapping updates).
    /// Inexact on purpose: a tile keeps its memory, and the texels last uploaded, while the
    /// game has unmapped it (wholly, or the unmapped part of a tile that is partly mapped):
    /// sampling there gives those texels, not zero. Sparse images exist only on drivers with
    /// strict residency (Device::IsSparseResidencyImageSupported), so unbound tiles read zero.
    struct SparseTileMemory {
        static constexpr u32 SlabTiles = 256;
        static constexpr u32 Unmapped = 0x8000'0000; ///< Slot flag: bound, the game unmapped it
        /// With Unmapped: marked in a tick after the older batch's (see unmapped_tick).
        static constexpr u32 UnmappedNew = 0x4000'0000;
        static constexpr u32 SlotMask = ~(Unmapped | UnmappedNew);
        struct Slab {
            VmaAllocation allocation{};
            VkDeviceMemory memory{};
            VkDeviceSize offset{};
            std::array<u64, SlabTiles / 64> used{};
            u32 used_count{};
        };
        u32 tail_lod{};    ///< Host levels from it on are the mip tail
        u32 layer_tiles{}; ///< Tiles of one layer's levels below the tail
        std::array<u32, 16> level_x{};    ///< Tiles across a level
        std::array<u32, 16> level_y{};
        std::array<u32, 16> level_base{}; ///< A level's first tile in its layer
        std::vector<u32> slot;        ///< Per tile: heap slot + 1 (| Unmapped), 0 without memory
        std::vector<u32> layer_bound; ///< Per layer: tiles with memory (tail aside)
        /// The slabs, freed with the image (moves hand them over).
        struct Slabs {
            Slabs() = default;
            Slabs(const Slabs&) = delete;
            Slabs& operator=(const Slabs&) = delete;
            Slabs(Slabs&& other) noexcept {
                *this = std::move(other);
            }
            Slabs& operator=(Slabs&& other) noexcept {
                Release();
                allocator = std::exchange(other.allocator, nullptr);
                list = std::move(other.list);
                other.list.clear();
                return *this;
            }
            ~Slabs() {
                Release();
            }
            void Release() noexcept {
                if (allocator != nullptr) {
                    for (const Slab& slab : list) {
                        allocator->FreeSparseMemory(slab.allocation);
                    }
                }
                list.clear();
            }
            const MemoryAllocator* allocator{};
            std::vector<Slab> list;
        };
        /// Heap slot = slab index * SlabTiles + tile in the slab. An emptied slab has no
        /// allocation (TextureCacheRuntime::RetireSparseMemory has it) until its index is reused.
        Slabs slabs;
        u64 unmapped_tiles{}; ///< Tiles with memory marked Unmapped
        /// Heap slots an unbind recorded in `tick` gave up: taken again only once the GPU has
        /// finished that tick (Image::SettleTileSlots).
        struct Freed {
            u64 tick;
            u32 first;
            u32 count;
        };
        std::vector<Freed> freed;
        /// Sharing by backing (Image::BindTilesAliased): per heap slot the tiles bound to it
        /// and its key (0: private), and the slot of each key. Without sharing every slot has
        /// one tile and these stay empty.
        bool aliased{};
        std::vector<u32> slot_refs;
        std::vector<u64> slot_key;
        std::unordered_map<u64, u32> by_key;
        /// HoldTileRemaps: per tile the tick in which its remap was first seen (0: none; made
        /// at the first remap), the tick of the last call and whether that was the image's
        /// first refresh in it, and the tick in which tiles were last held.
        std::vector<u64> remap_tick;
        u64 refresh_tick{};
        u64 held_tick{};
        u64 held_due{}; ///< Image::SparseHeldDue
        TileNotes notes; ///< Image::SparseNotes
        u32 remap_stalls{}; ///< Ticks in a row (first refreshes) in which tiles were held
        bool refresh_first{};
        u64 bound_tiles{}; ///< Tiles with a slot
        u64 used_slots{};  ///< Slots with a tile
        /// The scheduler tick of the last mark: draws recorded up to it (before the game
        /// unmapped the tiles) may still sample them, so they are unbound, and their heap slots
        /// given to other tiles, only once the GPU has finished that tick. In two batches, so
        /// that a game that unmaps something every frame cannot hold the unbind off for ever:
        /// the older batch takes the marks of one tick (unmapped_tick) and is unbound when
        /// that tick is done; marks of later ticks collect in the newer batch (UnmappedNew,
        /// unmapped_new_tick the last of them), which becomes the older one then.
        u64 unmapped_tick{};
        u64 unmapped_new_tick{};
        u64 unmapped_new{}; ///< Tiles of the newer batch (counted in unmapped_tiles too)
        /// Pages written or remapped since the last upload (Image::TileDuePages).
        VideoCommon::PageSet due;
    };
    /// Deletes it (null: nothing). Out of line and noexcept, see SparseTileMemory.
    [[gnu::noinline]] static void FreeSparseTiles(SparseTileMemory* tiles) noexcept;

    struct SparseLayerMemory {
        SparseLayerMemory() = default;
        SparseLayerMemory(const SparseLayerMemory&) = delete;
        SparseLayerMemory& operator=(const SparseLayerMemory&) = delete;
        SparseLayerMemory(SparseLayerMemory&& other) noexcept {
            *this = std::move(other);
        }
        SparseLayerMemory& operator=(SparseLayerMemory&& other) noexcept {
            Release();
            allocator = std::exchange(other.allocator, nullptr);
            requirements = other.requirements;
            sparse = other.sparse;
            width = other.width;
            height = other.height;
            levels = other.levels;
            tile_width = other.tile_width;
            tile_height = other.tile_height;
            layer_bytes = other.layer_bytes;
            layer_memory = std::move(other.layer_memory);
            other.layer_memory.clear();
            tiles = std::exchange(other.tiles, nullptr);
            tail_memory = std::exchange(other.tail_memory, VK_NULL_HANDLE);
            bound_bytes = other.bound_bytes;
            return *this;
        }
        ~SparseLayerMemory() {
            Release();
        }
        void Release() noexcept {
            FreeSparseTiles(std::exchange(tiles, nullptr));
            if (allocator == nullptr) {
                return;
            }
            for (const VmaAllocation allocation : layer_memory) {
                allocator->FreeSparseMemory(allocation);
            }
            allocator->FreeSparseMemory(tail_memory);
            layer_memory.clear();
            tail_memory = VK_NULL_HANDLE;
        }

        const MemoryAllocator* allocator{};
        VkMemoryRequirements requirements{};
        VkSparseImageMemoryRequirements sparse{};
        u32 width{};       ///< Host level 0
        u32 height{};
        u32 levels{};      ///< Host levels
        u32 tile_width{};  ///< Sparse block, in texels
        u32 tile_height{};
        VkDeviceSize layer_bytes{}; ///< One layer's levels before the mip tail, and its own tail
        /// Per layer, null until bound. With memory by tile: the layer's mip tail.
        std::vector<VmaAllocation> layer_memory;
        SparseTileMemory* tiles{}; ///< Memory by tile, when the image uses it (owned)
        VmaAllocation tail_memory{};             ///< The mip tail all layers share, if one
        VkDeviceSize bound_bytes{};
    };
    SparseLayerMemory sparse_layers;


    /// After InitSparseLayers: sets sparse_layers.tiles up when the image can get memory by tile.
    void InitSparseTiles();
    /// A run of up to `count` free heap slots as {first, count} (from a new slab when none is
    /// free). No slots when device memory ran out.
    std::pair<u32, u32> TakeTileSlots(u32 count);
    void FreeTileSlots(u32 first, u32 count);
    /// HoldTileRemaps' test for one tile (index into SparseTileMemory::slot) whose slot is of
    /// other memory than it shows now: true while it must stay.
    bool HoldRemap(size_t index);
    /// A tile leaves its heap slot: the slot is freed (FreeTileSlots) unless other tiles share
    /// it. Returns the slots freed (0 or 1).
    u32 ReleaseTileSlot(u32 slot);
    /// BindLayers with memory by tile: every tile of the layers.
    std::vector<u32> BindLayerTiles(std::span<const u32> layers);
    /// Records the binds (after what is recorded so far, before the next submit).
    void RecordSparseBinds(std::vector<VkSparseImageMemoryBind> image_binds,
                           std::vector<VkSparseMemoryBind> opaque_binds);

    /// Reads the image's sparse requirements; false when it can't be bound by layer.
    bool InitSparseLayers();

    vk::Image original_image;
    vk::Image scaled_image;

    vk::Buffer compute_unswizzle_buffer;
    VkDeviceSize compute_unswizzle_buffer_size = 0;
    bool has_compute_unswizzle_buffer = false;

    void AllocateComputeUnswizzleBuffer(u32 max_slices);

    // Use a pointer to field because it is relative, so that the object can be
    // moved without breaking the reference.
    vk::Image Image::*current_image{};

    std::vector<vk::ImageView> storage_image_views;
    std::vector<vk::ImageView> storage_layer_views; ///< By host level * layers + layer
    VkImageAspectFlags aspect_mask = 0;
    bool initialized = false;

    std::optional<Framebuffer> scale_framebuffer;
    std::optional<Framebuffer> normal_framebuffer;
    std::unique_ptr<ImageView> scale_view;
    std::unique_ptr<ImageView> normal_view;
};

class ImageView : public VideoCommon::ImageViewBase {
public:
    explicit ImageView(TextureCacheRuntime&, const VideoCommon::ImageViewInfo&, ImageId, Image&);
    explicit ImageView(TextureCacheRuntime&, const VideoCommon::ImageViewInfo&, ImageId, Image&,
                       const SlotVector<Image>&);
    explicit ImageView(TextureCacheRuntime&, const VideoCommon::ImageInfo&,
                       const VideoCommon::ImageViewInfo&, GPUVAddr);
    explicit ImageView(TextureCacheRuntime&, const VideoCommon::NullImageViewParams&);

    ~ImageView();

    ImageView(const ImageView&) = delete;
    ImageView& operator=(const ImageView&) = delete;

    ImageView(ImageView&&) = default;
    ImageView& operator=(ImageView&&) = default;

    /// EDEN_NX2_DEP_*: the view's mip levels on the host image (a trimmed image keeps only the
    /// guest's levels from host_level_offset on; copies and the driver count host levels)
    u32 dep_level = 0;
    u32 dep_levels = ~0U;

    [[nodiscard]] VkImageView DepthView();

    [[nodiscard]] VkImageView StencilView();

    [[nodiscard]] VkImageView ColorView();

    [[nodiscard]] VkImageView StorageView(Shader::TextureType texture_type,
                                          Shader::ImageFormat image_format);

    [[nodiscard]] bool IsRescaled() const noexcept;

    [[nodiscard]] VkImageView Handle(Shader::TextureType texture_type) const noexcept {
        return *image_views[static_cast<size_t>(texture_type)];
    }

    [[nodiscard]] VkImage ImageHandle() const noexcept {
        return image_handle;
    }

    [[nodiscard]] VkImageView RenderTarget() const noexcept {
        return render_target;
    }

    [[nodiscard]] VkSampleCountFlagBits Samples() const noexcept {
        return samples;
    }

    [[nodiscard]] bool SupportsDepthComparison() const noexcept {
        return supports_depth_comparison;
    }

    /// Whether the view samples a depth aspect (a D24S8 view can select its stencil instead,
    /// whose packed format still reports depth comparison).
    [[nodiscard]] bool HasDepthAspect() const noexcept {
        return has_depth_aspect;
    }

    /// Whether a handle table element of this view binds it (else the null image): the view has
    /// the type the shader samples and, for a depth-compare sample, a depth aspect of a format
    /// that can compare. The descriptor writer and FillImageViews' early reject share it.
    [[nodiscard]] bool TableBindable(Shader::TextureType texture_type,
                                     bool is_depth) const noexcept {
        return Handle(texture_type) != VK_NULL_HANDLE &&
               (!is_depth || (supports_depth_comparison && has_depth_aspect));
    }

    [[nodiscard]] bool RequiresBorderColorFormat() const noexcept {
        return requires_border_color_format;
    }

    [[nodiscard]] bool SupportsMinmaxFilter() const noexcept {
        return supports_minmax_filter;
    }

    [[nodiscard]] const VkComponentMapping& Swizzle() const noexcept {
        return swizzle_mapping;
    }

    [[nodiscard]] bool HasIdentitySwizzle() const noexcept {
        return has_identity_swizzle;
    }

    [[nodiscard]] GPUVAddr GpuAddr() const noexcept {
        return gpu_addr;
    }

    [[nodiscard]] u32 BufferSize() const noexcept {
        return buffer_size;
    }

private:
    struct StorageViews {
        std::array<vk::ImageView, Shader::NUM_TEXTURE_TYPES> signeds;
        std::array<vk::ImageView, Shader::NUM_TEXTURE_TYPES> unsigneds;
    };

    [[nodiscard]] vk::ImageView MakeView(VkFormat vk_format, VkImageAspectFlags aspect_mask,
                                         std::optional<Shader::TextureType> texture_type = std::nullopt);

    const Device* device = nullptr;
    const SlotVector<Image>* slot_images = nullptr;

    std::array<vk::ImageView, Shader::NUM_TEXTURE_TYPES> image_views;
    std::optional<StorageViews> storage_views;
    vk::ImageView typeless_storage_view;
    vk::ImageView depth_view;
    vk::ImageView stencil_view;
    vk::ImageView color_view;
    vk::Image null_image;
    VkImage image_handle = VK_NULL_HANDLE;
    VkImageView render_target = VK_NULL_HANDLE;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    u32 buffer_size = 0;

    VkComponentMapping swizzle_mapping{};

    bool supports_depth_comparison = false;
    bool has_depth_aspect = false;
    bool requires_border_color_format = false;
    bool supports_minmax_filter = false;
    bool has_identity_swizzle = true;
};

class ImageAlloc : public VideoCommon::ImageAllocBase {};

class CustomBorderColorBudget {
public:
    CustomBorderColorBudget() = default;
    ~CustomBorderColorBudget();

    CustomBorderColorBudget(const CustomBorderColorBudget&) = delete;
    CustomBorderColorBudget& operator=(const CustomBorderColorBudget&) = delete;

    CustomBorderColorBudget(CustomBorderColorBudget&& rhs) noexcept;
    CustomBorderColorBudget& operator=(CustomBorderColorBudget&& rhs) noexcept;

    bool TryAcquire(const Device& device, size_t count);

private:
    void Release() noexcept;

    const Device* device_ptr = nullptr;
    size_t held = 0;
};

class Sampler {
public:
    explicit Sampler(TextureCacheRuntime&, const Tegra::Texture::TSCEntry&);

    [[nodiscard]] VkSampler Handle() const noexcept {
        return *variants.front().sampler;
    }

    /// Sampler for `image_view`, with the raw TIC min_lod_clamp and mip_lod_bias of the texture
    /// binding applied on top of the TSC's minimum LOD and bias.
    [[nodiscard]] VkSampler HandleFor(const ImageView& image_view, bool is_depth,
                                      u16 tic_min_lod_clamp, u16 tic_mip_lod_bias);
    /// The first and the last of a view's `levels` levels that a sample can read with this clamp of the texture header, counted from the view's first one.
    /// (A gather reads the first one, whatever the limits.)
    [[nodiscard]] std::pair<s32, s32> Levels(u16 tic_min_lod_clamp, s32 levels) const noexcept;

private:
    /// The limits a variant is made with.
    [[nodiscard]] std::pair<f32, f32> LodLimits(u16 tic_min_lod_clamp) const noexcept;

    struct VariantKey {
        bool reduce_anisotropy;
        bool force_nearest;
        bool drop_reduction;
        bool drop_custom_border;
        bool srgb_border;
        std::array<VkComponentSwizzle, 4> swizzle;
        u16 tic_min_lod_clamp; ///< Raw TIC fields, zero when not applied
        u16 tic_mip_lod_bias;

        bool operator==(const VariantKey&) const noexcept = default;

        [[nodiscard]] bool HasSwizzle() const noexcept {
            return swizzle != std::array<VkComponentSwizzle, 4>{};
        }
    };

    struct Variant {
        VariantKey key;
        vk::Sampler sampler;
    };

    static constexpr size_t MAX_VARIANTS = 32;

    [[nodiscard]] VariantKey MakeKey(const ImageView& image_view, bool is_depth,
                                     u16 tic_min_lod_clamp, u16 tic_mip_lod_bias) const noexcept;
    [[nodiscard]] VkSampler Find(const VariantKey& key) const noexcept;
    VkSampler Emplace(VariantKey key);

    CustomBorderColorBudget custom_border_color_budget;
    std::vector<Variant> variants;

    const Device* device_ptr{nullptr};
    VkSamplerCreateInfo base_ci{};
    VkSamplerReductionModeEXT reduction_mode{VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE_EXT};
    std::array<float, 4> border_color{};
    std::array<float, 4> srgb_border_color{};
    f32 default_anisotropy{1.0f};

    bool has_added_anisotropy{};
    bool has_linear_filtering{};
    bool has_depth_comparison{};
    bool has_minmax_reduction{};
    bool has_custom_border_colors{};
    bool has_srgb_border_color{};
    bool needs_swizzle_mapping{};
    bool applies_tic_lod{}; ///< Mipmapped (TIC LOD fields mean something)
};

struct TextureCacheParams {
    static constexpr bool ENABLE_VALIDATION = true;
    static constexpr bool FRAMEBUFFER_BLITS = false;
    static constexpr bool HAS_EMULATED_COPIES = false;
    static constexpr bool HAS_DEVICE_MEMORY_INFO = true;
    static constexpr bool IMPLEMENTS_ASYNC_DOWNLOADS = true;
    static constexpr bool HAS_MSAA_DOWNLOADS = true;

    using Runtime = Vulkan::TextureCacheRuntime;
    using Image = Vulkan::Image;
    using ImageAlloc = Vulkan::ImageAlloc;
    using ImageView = Vulkan::ImageView;
    using Sampler = Vulkan::Sampler;
    using Framebuffer = Vulkan::Framebuffer;
    using AsyncBuffer = Vulkan::StagingBufferRef;
    using BufferType = VkBuffer;
};

using TextureCache = VideoCommon::TextureCache<TextureCacheParams>;

/// Provenance (EDEN_NX2_PROV, nx2_prov.h): notes the sampled views (textures, texture and image
/// buffers) and storage images of one shader stage (5 = compute) of the draw/dispatch being
/// configured, `views` pointing at that stage's first view (FillImageViews order: texture
/// buffers, image buffers, textures, images). Out of line and called unconditionally (no branch
/// in the caller): Configure keeps its PGO profile. `images`: note the storage images too
/// (compute notes its own). No-op while no window is open.
[[gnu::noinline]] void ProvNoteStageViews(u32 stage, const Shader::Info& info,
                                          const VideoCommon::ImageViewInOut* views,
                                          TextureCache& texture_cache, bool images) noexcept;

/// ProvNoteStageViews for each stage in `stage_mask` (bit n: stage n) of a draw, `views` the
/// draw's views (FillImageViews order, stage by stage).
[[gnu::noinline]] void ProvNoteGraphicsViews(const Shader::Info* stage_infos, u32 stage_mask,
                                             const VideoCommon::ImageViewInOut* views,
                                             TextureCache& texture_cache) noexcept;

} // namespace Vulkan
