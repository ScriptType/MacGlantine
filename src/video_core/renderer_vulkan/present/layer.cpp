// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2024 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <variant>
#include "common/nx2_early_done.h"
#include "video_core/present.h"
#include "video_core/renderer_vulkan/present/anti_alias_pass.h"
/* X11 defines */
#undef Success
#undef BadValue
#include "video_core/renderer_vulkan/vk_rasterizer.h"

#include "common/settings.h"
#include "video_core/framebuffer_config.h"
#include "video_core/renderer_vulkan/present/fsr.h"
#include "video_core/renderer_vulkan/present/fsr3.h"
#include "video_core/renderer_vulkan/present/sgsr.h"
#include "video_core/renderer_vulkan/present/fxaa.h"
#include "video_core/renderer_vulkan/present/layer.h"
#ifdef HAS_RESHADE
#include "video_core/post_processing/fx_chain.h"
#include "video_core/renderer_vulkan/present/post_process.h"
#endif
#include "video_core/renderer_vulkan/present/present_push_constants.h"
#include "video_core/renderer_vulkan/present/smaa.h"
#include "video_core/renderer_vulkan/present/util.h"
#include "video_core/renderer_vulkan/vk_blit_screen.h"
#include "video_core/textures/decoders.h"
#include "common/nx2_direct_hook.h"
#include "video_core/nx2_coh_book_feed.h"
#include "video_core/nx2_perf_counters.h"

namespace Vulkan {

namespace {

u32 GetBytesPerPixel(const Tegra::FramebufferConfig& framebuffer) {
    using namespace VideoCore::Surface;
    return BytesPerBlock(PixelFormatFromGPUPixelFormat(framebuffer.pixel_format));
}

std::size_t GetSizeInBytes(const Tegra::FramebufferConfig& framebuffer) {
    // Vulkan reads packed rows (bufferRowLength = 0). Changing the guest tile pitch
    // must not move any in-flight slot. Keep even an odd RGB565 image aligned.
    const std::size_t bytes = std::size_t{framebuffer.width} * framebuffer.height * GetBytesPerPixel(framebuffer);
    return (bytes + 3) & ~std::size_t{3};
}

VkFormat GetFormat(const Tegra::FramebufferConfig& framebuffer) {
    switch (framebuffer.pixel_format) {
    case Service::android::PixelFormat::Rgba8888:
    case Service::android::PixelFormat::Rgbx8888:
        return VK_FORMAT_A8B8G8R8_UNORM_PACK32;
    case Service::android::PixelFormat::Rgb565:
        return VK_FORMAT_R5G6B5_UNORM_PACK16;
    case Service::android::PixelFormat::Bgra8888:
        return VK_FORMAT_B8G8R8A8_UNORM;
    case Service::android::PixelFormat::Rgba1010102:
        return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    case Service::android::PixelFormat::RgbaFp16:
        return VK_FORMAT_R16G16B16A16_SFLOAT;
    default:
        UNIMPLEMENTED_MSG("Unknown framebuffer pixel format: {}",
                          static_cast<u32>(framebuffer.pixel_format));
        return VK_FORMAT_A8B8G8R8_UNORM_PACK32;
    }
}

} // Anonymous namespace

Layer::Layer(const Device& device, MemoryAllocator& memory_allocator_, Scheduler& scheduler_, Tegra::MaxwellDeviceMemoryManager& device_memory_, size_t image_count_, VkExtent2D output_size, VkDescriptorSetLayout layout, const PresentFilters& filters_)
    : memory_allocator(memory_allocator_)
    , scheduler(scheduler_)
    , device_memory(device_memory_)
    , filters(filters_)
    , image_count(image_count_)
{
    CreateDescriptorPool(device);
    CreateDescriptorSets(device, layout);
    if (filters.get_scaling_filter() == Settings::ScalingFilter::Fsr) {
        sr_filter.emplace<FSR>(device, memory_allocator, image_count, output_size);
    } else if (filters.get_scaling_filter() == Settings::ScalingFilter::Sgsr) {
        sr_filter.emplace<SGSR>(device, memory_allocator, image_count, output_size, false);
    } else if (filters.get_scaling_filter() == Settings::ScalingFilter::SgsrEdge) {
        sr_filter.emplace<SGSR>(device, memory_allocator, image_count, output_size, true);
    } else if (filters.get_scaling_filter() == Settings::ScalingFilter::Fsr3) {
        sr_filter.emplace<FSR3>(device, memory_allocator, image_count, output_size);
    }
}

Layer::~Layer() {
    // Live list removal preflights every layer. Final destruction is renderer teardown.
    (void)ReleaseRawImages();
}

bool Layer::ConfigureDraw(const Device& device, PresentPushConstants* out_push_constants,
                          VkDescriptorSet* out_descriptor_set, RasterizerVulkan& rasterizer,
                          VkSampler sampler, size_t image_index,
                          const Tegra::FramebufferConfig& framebuffer,
                          const Layout::FramebufferLayout& layout, const HdrPresent& output) {
    const auto texture_info = rasterizer.AccelerateDisplay(
        framebuffer, framebuffer.address + framebuffer.offset, framebuffer.stride);
    if (!texture_info && framebuffer.address + framebuffer.offset != 0) {
        // No image has it: it is shown from memory (UpdateRawImage). What a buffer copy, a save or an image of another shape has newer lands first.
        const DAddr begin = framebuffer.address + framebuffer.offset;
        const u64 size = Tegra::RawPictureSize(framebuffer);
        const bool brings = !VideoCommon::CohBook::Feed::MemoryHas(begin, begin + size);
        VideoCommon::CohBook::Feed::ScreenFromMemory(brings);
        if (brings) rasterizer.FlushRegion(begin, size, VideoCommon::CacheType::TextureCache | VideoCommon::CacheType::BufferCache);
        (void)Common::Nx2Direct::BeforeGuestRead(begin, size);
    }
    const u32 texture_width = texture_info ? texture_info->width : framebuffer.width;
    const u32 texture_height = texture_info ? texture_info->height : framebuffer.height;
    const u32 scaled_width = texture_info ? texture_info->scaled_width : texture_width;
    const u32 scaled_height = texture_info ? texture_info->scaled_height : texture_height;
    const bool use_accelerated = texture_info.has_value();
    const bool hdr_output = output.IsHdr();
    const bool is_applet =
        (framebuffer.layer_stack_mask & Service::Nvnflinger::LayerStackBit(
                                            Service::Nvnflinger::LayerStackId::Recording)) == 0;

    if (!RefreshResources(device, framebuffer)) [[unlikely]] {
        return false;
    }
    if (!hdr_output && !SetAntiAliasPass(device)) [[unlikely]] {
        return false;
    }
#ifdef HAS_RESHADE
    if (!SetPostProcessPass(device, is_applet || hdr_output)) [[unlikely]] {
        return false;
    }
#endif

    // Finish any pending renderpass
    scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Other);
    if (!scheduler.Wait(resource_ticks[image_index])) [[unlikely]] {
        return false;
    }
    SCOPE_EXIT {
        resource_ticks[image_index] = scheduler.CurrentTick();
    };

    if (!use_accelerated) {
        if (!UpdateRawImage(framebuffer, image_index)) [[unlikely]] {
            return true; // nothing of it to show: this layer is left out, the others are drawn
        }
    }

    VkImage source_image = texture_info ? texture_info->image : *raw_images[image_index];
    VkImageView source_image_view =
        texture_info ? texture_info->image_view : *raw_image_views[image_index];

    const HdrConvertParams convert = MakeHdrConvertParams(framebuffer, output);
    if (NeedsHdrConvert(convert)) {
        if (!hdr_convert || hdr_convert->Extent().width != scaled_width ||
            hdr_convert->Extent().height != scaled_height) {
            for (const u64 tick : resource_ticks) {
                if (!scheduler.Wait(tick)) [[unlikely]] {
                    return false;
                }
            }
            hdr_convert.emplace(device, memory_allocator, image_count,
                                VkExtent2D{scaled_width, scaled_height});
        }
        hdr_convert->Draw(device, scheduler, image_index, convert, &source_image,
                          &source_image_view);
    }

    // An HDR frame bypasses anti-aliasing, post-processing and upscaling (SDR shaders).
    if (!hdr_output) {
        if (auto* fxaa = std::get_if<FXAA>(&anti_alias)) {
            fxaa->Draw(device, scheduler, image_index, &source_image, &source_image_view);
        } else if (auto* smaa = std::get_if<SMAA>(&anti_alias)) {
            smaa->Draw(device, scheduler, image_index, &source_image, &source_image_view);
        }
    }

#ifdef HAS_RESHADE
    if (post_process.has_value()) {
        post_process->Draw(device, scheduler, image_index, &source_image, &source_image_view);
    }
#endif

    auto crop_rect = Tegra::NormalizeCrop(framebuffer, texture_width, texture_height);
    const VkExtent2D render_extent{
        .width = scaled_width,
        .height = scaled_height,
    };

    if (!hdr_output) {
        // FSR is an upscaler. For a smaller window keep the original crop and
        // let the existing bilinear presentation pass sample it directly.
        const bool spatial_fsr = std::holds_alternative<FSR>(sr_filter) ||
                                 std::holds_alternative<FSR3>(sr_filter);
        if (spatial_fsr && (crop_rect.GetWidth() * scaled_width > layout.screen.GetWidth() + 0.5f ||
                            crop_rect.GetHeight() * scaled_height > layout.screen.GetHeight() + 0.5f)) {
            LOG_DEBUG(Render_Vulkan, "Presenting a reduced FSR picture with bilinear filtering");
        } else if (auto* fsr = std::get_if<FSR>(&sr_filter)) {
            source_image_view = fsr->Draw(device, scheduler, image_index, source_image, source_image_view, render_extent, crop_rect);
            crop_rect = {0, 0, 1, 1};
        } else if (auto* sgsr = std::get_if<SGSR>(&sr_filter)) {
            if (!is_applet) {
                source_image_view = sgsr->Draw(device, scheduler, image_index, source_image,
                                               source_image_view, render_extent, crop_rect);
                crop_rect = {0, 0, 1, 1};
            }
        } else if (auto* fsr3 = std::get_if<FSR3>(&sr_filter)) {
            source_image_view = fsr3->Draw(device, scheduler, image_index, source_image,
                                           source_image_view, render_extent, crop_rect);
            crop_rect = {0, 0, 1, 1};
        }
    }

    SetMatrixData(device, *out_push_constants, layout);
    SetVertexData(device, *out_push_constants, layout, crop_rect);

    UpdateDescriptorSet(device, source_image_view, sampler, image_index);
    *out_descriptor_set = descriptor_sets[image_index];
    return true;
}

void Layer::CreateDescriptorPool(const Device& device) {
    descriptor_pool = CreateWrappedDescriptorPool(device, image_count, image_count);
}

void Layer::CreateDescriptorSets(const Device& device, VkDescriptorSetLayout layout) {
    const std::vector layouts(image_count, layout);
    descriptor_sets = CreateWrappedDescriptorSets(descriptor_pool, layouts);
}

void Layer::CreateStagingBuffer(const Device& device, const Tegra::FramebufferConfig& framebuffer) {
    const VkBufferCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = CalculateBufferSize(framebuffer),
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                 VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };

    buffer = VideoCommon::EntryCheck::HostOnly(VideoCommon::EntryCheck::Why::Present, memory_allocator.CreateBuffer(ci, MemoryUsage::Upload));
}

void Layer::CreateRawImages(const Device& device, const Tegra::FramebufferConfig& framebuffer) {
    const auto format = GetFormat(framebuffer);
    resource_ticks.resize(image_count);
    raw_images.resize(image_count);
    raw_image_views.resize(image_count);

    for (size_t i = 0; i < image_count; ++i) {
        raw_images[i] =
            CreateWrappedImage(memory_allocator, {framebuffer.width, framebuffer.height}, format);
        raw_image_views[i] = CreateWrappedImageView(device, raw_images[i], format);
    }
}

bool Layer::RefreshResources(const Device& device, const Tegra::FramebufferConfig& framebuffer) {
    if (framebuffer.width == raw_width && framebuffer.height == raw_height &&
        framebuffer.pixel_format == pixel_format && !raw_images.empty()) {
        return true;
    }
    if (!ReleaseRawImages()) [[unlikely]] {
        return false;
    }

    raw_width = framebuffer.width;
    raw_height = framebuffer.height;
    pixel_format = framebuffer.pixel_format;
    anti_alias.emplace<std::monostate>();

    CreateStagingBuffer(device, framebuffer);
    CreateRawImages(device, framebuffer);
    return true;
}

bool Layer::SetAntiAliasPass(const Device& device) {
    if (!std::holds_alternative<std::monostate>(anti_alias) && anti_alias_setting == filters.get_anti_aliasing())
        return true;
    if (!std::holds_alternative<std::monostate>(anti_alias) && !WaitForResources()) {
        return false;
    }

    anti_alias_setting = filters.get_anti_aliasing();

    const VkExtent2D render_area{
        .width = Settings::values.resolution_info.ScaleUp(raw_width),
        .height = Settings::values.resolution_info.ScaleUp(raw_height),
    };

    switch (anti_alias_setting) {
    case Settings::AntiAliasing::Fxaa:
        anti_alias.emplace<FXAA>(device, memory_allocator, image_count, render_area);
        break;
    case Settings::AntiAliasing::Smaa:
        anti_alias.emplace<SMAA>(device, memory_allocator, image_count, render_area);
        break;
    default:
        anti_alias.emplace<std::monostate>();
        break;
    }
    return true;
}

#ifdef HAS_RESHADE
bool Layer::SetPostProcessPass(const Device& device, bool is_applet) {
    if (is_applet) {
        post_process.reset();
        return true;
    }
    const VkExtent2D render_area{
        .width = Settings::values.resolution_info.ScaleUp(raw_width),
        .height = Settings::values.resolution_info.ScaleUp(raw_height),
    };

    const u64 generation = VideoCore::FxChain::Instance().Snapshot().generation;
    const bool enabled = Settings::values.post_shader_enabled.GetValue();

    if (post_process_generation == generation && post_process_enabled == enabled &&
        post_process_extent.width == render_area.width &&
        post_process_extent.height == render_area.height) {
        return true;
    }

    for (const u64 tick : resource_ticks) {
        if (!scheduler.Wait(tick)) [[unlikely]] {
            return false;
        }
    }

    post_process_generation = generation;
    post_process_enabled = enabled;
    post_process_extent = render_area;
    post_process.reset();

    if (!enabled || VideoCore::FxChain::Instance().Size() == 0) {
        return true;
    }

    post_process.emplace(device, memory_allocator, scheduler, image_count, render_area);

    if (post_process->Empty()) {
        post_process.reset();
    }
    return true;
}
#endif

bool Layer::WaitForResources() {
    for (const u64 tick : resource_ticks) {
        if (!scheduler.Wait(tick)) [[unlikely]] {
            return false;
        }
    }
    return true;
}

bool Layer::ReleaseRawImages() {
    if (!WaitForResources()) [[unlikely]] {
        return false;
    }
    raw_images.clear();
    buffer.reset();
    return true;
}

u64 Layer::CalculateBufferSize(const Tegra::FramebufferConfig& framebuffer) const {
    return GetSizeInBytes(framebuffer) * image_count;
}

u64 Layer::GetRawImageOffset(const Tegra::FramebufferConfig& framebuffer,
                             size_t image_index) const {
    return GetSizeInBytes(framebuffer) * image_index;
}

void Layer::SetMatrixData(const Device& device, PresentPushConstants& data, const Layout::FramebufferLayout& layout) const {
    data.modelview_matrix = MakeOrthographicMatrix(f32(layout.width), static_cast<f32>(layout.height));
}

void Layer::SetVertexData(const Device& device, PresentPushConstants& data, const Layout::FramebufferLayout& layout, const Common::Rectangle<f32>& crop) const {
    // Map the coordinates to the screen.
    const auto& screen = layout.screen;
    const auto x = f32(screen.left);
    const auto y = f32(screen.top);
    const auto w = f32(screen.GetWidth());
    const auto h = f32(screen.GetHeight());

    data.vertices[0] = ScreenRectVertex(x, y, crop.left, crop.top);
    data.vertices[1] = ScreenRectVertex(x + w, y, crop.right, crop.top);
    data.vertices[2] = ScreenRectVertex(x, y + h, crop.left, crop.bottom);
    data.vertices[3] = ScreenRectVertex(x + w, y + h, crop.right, crop.bottom);
}

void Layer::UpdateDescriptorSet(const Device& device, VkImageView image_view, VkSampler sampler, size_t image_index) {
    const VkDescriptorImageInfo image_info{
        .sampler = sampler,
        .imageView = image_view,
        .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
    };

    const VkWriteDescriptorSet sampler_write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .pNext = nullptr,
        .dstSet = descriptor_sets[image_index],
        .dstBinding = 0,
        .dstArrayElement = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .pImageInfo = &image_info,
        .pBufferInfo = nullptr,
        .pTexelBufferView = nullptr,
    };

    device.GetLogical().UpdateDescriptorSets(std::array{sampler_write}, {});
}

bool Layer::UpdateRawImage(const Tegra::FramebufferConfig& framebuffer, size_t image_index) {
    const std::span<u8> mapped_span = buffer.Mapped();

    const u64 image_offset = GetRawImageOffset(framebuffer, image_index);

    const DAddr framebuffer_addr = framebuffer.address + framebuffer.offset;
    // (EDEN_NX2_EARLY_DONE: the memory marked for this picture, RendererVulkan::RawPictureMoved)
    const u8* const host_ptr = !Common::EarlyDone::on ? device_memory.GetPointer<u8>(framebuffer_addr)
                               : framebuffer.raw.size != 0 ? Common::PageGate::g_backing + framebuffer.raw.offset : nullptr;

    const u32 bytes_per_pixel = GetBytesPerPixel(framebuffer);
    const u64 linear_size{GetSizeInBytes(framebuffer)};
    const u64 tiled_size{Tegra::RawPictureSize(framebuffer)};
    if (!host_ptr || image_offset > mapped_span.size() || linear_size > mapped_span.size() - image_offset ||
        !Tegra::Texture::HasRuns(bytes_per_pixel, framebuffer.stride, 0, framebuffer.width)) [[unlikely]] {
        static u32 logged{};
        if (logged++ < 8) {
            LOG_ERROR(Render_Vulkan, "Invalid raw picture {}x{} stride {} at slot {}, layer left out",
                      framebuffer.width, framebuffer.height, framebuffer.stride, image_index);
        }
        return false;
    }
    const auto linear = mapped_span.subspan(image_offset, linear_size);
    const std::span tiled{host_ptr, tiled_size};
    if (framebuffer.stride == framebuffer.width) {
        Tegra::Texture::UnswizzleTexture(linear, tiled, bytes_per_pixel, framebuffer.width,
                                         framebuffer.height, 1, Tegra::RawBlockHeightLog2, 0, 1,
                                         framebuffer.native_tiling);
    } else {
        LOG_DEBUG(Render_Vulkan, "Raw picture {}x{} stride {} at slot {}", framebuffer.width,
                  framebuffer.height, framebuffer.stride, image_index);
        Tegra::Texture::UnswizzleSubrect(linear, tiled, bytes_per_pixel, framebuffer.stride,
                                         framebuffer.height, 1, 0, 0, framebuffer.width,
                                         framebuffer.height, Tegra::RawBlockHeightLog2, 0,
                                         framebuffer.width * bytes_per_pixel, framebuffer.native_tiling);
    }
    buffer.Flush();  // Ensure host writes are visible before the GPU copy.

    const VkBufferImageCopy copy{
        .bufferOffset = image_offset,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource =
            {
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .mipLevel = 0,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
        .imageOffset = {.x = 0, .y = 0, .z = 0},
        .imageExtent =
            {
                .width = framebuffer.width,
                .height = framebuffer.height,
                .depth = 1,
            },
    };
    scheduler.Record([this, copy, index = image_index](vk::CommandBuffer cmdbuf) {
        const VkImage image = *raw_images[index];
        const VkImageMemoryBarrier base_barrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = 0,
            .dstAccessMask = 0,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image,
            .subresourceRange{
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
        };
        VkImageMemoryBarrier read_barrier = base_barrier;
        read_barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        read_barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        read_barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

        VkImageMemoryBarrier write_barrier = base_barrier;
        write_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        write_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        write_barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                               read_barrier);
        cmdbuf.CopyBufferToImage(*buffer, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, copy);
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               0, write_barrier);
    });
    return true;
}

} // namespace Vulkan
