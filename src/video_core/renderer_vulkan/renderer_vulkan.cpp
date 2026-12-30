// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <fmt/ranges.h>

#include "common/nx2_early_done.h"
#include "common/display_hdr.h"
#include "common/logging.h"
#include <ranges>
#include "common/scope_exit.h"
#include "common/nx2_host_fault.h"
#include "common/settings.h"
#include "core/core_timing.h"
#include "core/frontend/graphics_context.h"
#include "video_core/capture.h"
#include "video_core/gpu.h"
#include "video_core/present.h"
#include "video_core/renderer_vulkan/present/util.h"
#ifdef HAS_RESHADE
#include "video_core/post_processing/fx_chain.h"
#endif
#include "video_core/renderer_vulkan/renderer_vulkan.h"
#include "video_core/renderer_vulkan/vk_blit_screen.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_state_tracker.h"
#include "video_core/renderer_vulkan/vk_swapchain.h"
#include "video_core/textures/decoders.h"
#include "video_core/vulkan_common/vk_enum_string_helper.h"
#include "video_core/vulkan_common/vulkan_debug_callback.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_instance.h"
#include "video_core/vulkan_common/vulkan_library.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_surface.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#ifdef __ANDROID__
#include <jni.h>
#endif
namespace Vulkan {
namespace {

constexpr VkExtent2D CaptureImageSize{
    .width = VideoCore::Capture::LinearWidth,
    .height = VideoCore::Capture::LinearHeight,
};

#ifdef HAS_LSFG
[[nodiscard]] VkExtent2D GuestExtent(std::span<const Tegra::FramebufferConfig> framebuffers) {
    if (framebuffers.empty()) {
        return VkExtent2D{};
    }

    const auto& framebuffer = framebuffers.front();
    if (framebuffer.crop_rect.IsEmpty()) {
        return VkExtent2D{.width = framebuffer.width, .height = framebuffer.height};
    }
    return VkExtent2D{
        .width = static_cast<u32>(framebuffer.crop_rect.GetWidth()),
        .height = static_cast<u32>(framebuffer.crop_rect.GetHeight()),
    };
}
#endif

constexpr VkExtent3D CaptureImageExtent{
    .width = VideoCore::Capture::LinearWidth,
    .height = VideoCore::Capture::LinearHeight,
    .depth = VideoCore::Capture::LinearDepth,
};

constexpr VkFormat CaptureFormat = VK_FORMAT_A8B8G8R8_UNORM_PACK32;

std::string GetReadableVersion(u32 version) {
    return fmt::format("{}.{}.{}", VK_VERSION_MAJOR(version), VK_VERSION_MINOR(version),
                       VK_VERSION_PATCH(version));
}

std::string GetDriverVersion(const Device& device) {
    // Extracted from
    // https://github.com/SaschaWillems/vulkan.gpuinfo.org/blob/5dddea46ea1120b0df14eef8f15ff8e318e35462/functions.php#L308-L314
    const u32 version = device.GetDriverVersion();

    if (device.GetDriverID() == VK_DRIVER_ID_NVIDIA_PROPRIETARY) {
        const u32 major = (version >> 22) & 0x3ff;
        const u32 minor = (version >> 14) & 0x0ff;
        const u32 secondary = (version >> 6) & 0x0ff;
        const u32 tertiary = version & 0x003f;
        return fmt::format("{}.{}.{}.{}", major, minor, secondary, tertiary);
    }
    if (device.GetDriverID() == VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS) {
        const u32 major = version >> 14;
        const u32 minor = version & 0x3fff;
        return fmt::format("{}.{}", major, minor);
    }
    return GetReadableVersion(version);
}

std::string BuildCommaSeparatedExtensions(
    const std::set<std::string, std::less<>>& available_extensions) {
    return fmt::format("{}", fmt::join(available_extensions, ","));
}

// Something the player has switched on that an HDR frame has to leave out (Layer::ConfigureDraw,
// RendererVulkan::Composite).
bool WantsSdrEffects() {
    const auto& values = Settings::values;
    if (values.anti_aliasing.GetValue() != Settings::AntiAliasing::None ||
        values.frame_gen.GetValue()) {
        return true;
    }
    switch (values.scaling_filter.GetValue()) {
    case Settings::ScalingFilter::Fsr:
    case Settings::ScalingFilter::Fsr3:
    case Settings::ScalingFilter::Sgsr:
    case Settings::ScalingFilter::SgsrEdge:
        return true;
    default:
        break;
    }
#ifdef HAS_RESHADE
    return values.post_shader_enabled.GetValue() && VideoCore::FxChain::Instance().Size() != 0;
#else
    return false;
#endif
}

// Auto stays SDR while such an effect is on; On shows HDR without it.
Settings::HdrMode EffectiveHdrMode() {
    const auto mode = Settings::values.hdr_mode.GetValue();
    return mode == Settings::HdrMode::Auto && WantsSdrEffects() ? Settings::HdrMode::Off : mode;
}

// The swapchain format and colour space to present in: an HDR pair the surface lists while HDR
// output is on (Off/On/Auto with the screen's state), else SDR.
VkSurfaceFormatKHR ChooseOutputFormat(const vk::PhysicalDevice& physical, VkSurfaceKHR surface) {
    const auto& monitor = Common::DisplayHdrMonitor::Instance();
    const auto output = Common::ResolveHdrOutput(
        monitor.Current(), EffectiveHdrMode(),
        Settings::values.hdr_peak_luminance.GetValue(),
        Settings::values.hdr_reference_white.GetValue());
    if (output.enabled) {
        const auto formats = physical.GetSurfaceFormatsKHR(surface);
        const auto hdr =
            ChooseHdrSurfaceFormat(formats, Settings::values.hdr_swapchain.GetValue());
        if (hdr) {
            return *hdr;
        }
        LOG_WARNING(Render_Vulkan,
                    "HDR output is on, but the surface lists no HDR10 or scRGB format");
    }
#ifdef __ANDROID__
    return {VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
#else
    return {VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
#endif
}

} // Anonymous namespace

Device CreateDevice(const vk::Instance& instance, const vk::InstanceDispatch& dld, VkSurfaceKHR surface) {
    const vk::PhysicalDevice physical_device(SelectPhysicalDevice(instance, dld), dld);
    return Device(*instance, physical_device, surface, dld);
}

RendererVulkan::RendererVulkan(Core::Frontend::EmuWindow& emu_window,
                               Tegra::MaxwellDeviceMemoryManager& device_memory_,
                               Tegra::GPU& gpu_,
                               std::unique_ptr<Core::Frontend::GraphicsContext> context_)
try
    : RendererBase(emu_window, std::move(context_))
    , device_memory(device_memory_)
    , gpu(gpu_)
    , library(OpenLibrary(context.get()))
    , dld()
    // Create raw Vulkan instance first
    , instance(CreateInstance(*library,
                            dld,
                            VK_API_VERSION_1_1,
                            render_window.GetWindowInfo().type,
                            Settings::values.renderer_debug.GetValue()))
    // Create debug messenger if debug is enabled
    , debug_messenger(Settings::values.renderer_debug
                          ? CreateDebugUtilsCallback(instance)
                          : CreateDriverErrorCallback(instance, dld))
    // Create surface
    , surface(CreateSurface(instance, render_window.GetWindowInfo()))
    , device(CreateDevice(instance, dld, *surface))
    , memory_allocator(device)
    , state_tracker()
    , scheduler(device, state_tracker)
    , swapchain(*surface,
                device,
                scheduler,
               render_window.GetFramebufferLayout().width,
               render_window.GetFramebufferLayout().height,
               ChooseOutputFormat(device.GetPhysical(), *surface))
    , present_manager(instance,
                      render_window,
                      device,
                      memory_allocator,
                      scheduler,
                      swapchain,
                      surface)
    , blit_swapchain(device_memory,
                   device,
                   memory_allocator,
                   present_manager,
                   scheduler,
                   PresentFiltersForDisplay)
    , blit_capture(device_memory,
                   device,
                   memory_allocator,
                   present_manager,
                   scheduler,
                   PresentFiltersForDisplay)
    , blit_applet(device_memory,
                  device,
                  memory_allocator,
                  present_manager,
                  scheduler,
                  PresentFiltersForAppletCapture)
    , rasterizer(render_window, gpu, device_memory, device, memory_allocator, state_tracker, scheduler)
#ifdef HAS_LSFG
    , frame_gen(memory_allocator, scheduler)
#endif
{

    if (Settings::values.renderer_force_max_clock.GetValue() && device.ShouldBoostClocks()) {
        turbo_mode.emplace(instance, dld);
        scheduler.RegisterOnSubmit([this] { turbo_mode->QueueSubmitted(); });
    }

#ifdef HAS_RESHADE
    VideoCore::FxChain::Instance().LoadFromSettings();
#endif

    Report();
} catch (const vk::Exception& exception) {
    LOG_ERROR(Render_Vulkan, "Vulkan initialization failed with error: {}", exception.what());
    throw std::runtime_error{fmt::format("Vulkan initialization error {}", exception.what())};
}

void RendererVulkan::StopBuilds() {
    rasterizer.StopBuilds();
}

RendererVulkan::~RendererVulkan() {
    scheduler.RegisterOnSubmit([] {});
    // Recorded commands use what is destroyed from here on: applet_frame, drawn with every
    // presented frame, goes before the rasterizer, whose destructor would run them.
    const bool commands_ran = scheduler.WorkerExecuted(scheduler.RecordedChunkSequence());
    try {
        void(scheduler.Finish());
    } catch (const std::exception& error) {
        LOG_ERROR(Render_Vulkan, "Finishing the GPU work at shutdown failed: {}", error.what());
    }
    // After a host graphics fault Finish returns at once, with commands still queued.
    scheduler.WaitWorker();
    LOG_INFO(Render_Vulkan, "Renderer closing: recorded commands were {} at shutdown",
             commands_ran ? "all run" : "still waiting, run now");
    void(device.GetLogical().WaitIdle());
}

void RendererVulkan::Composite(std::span<const Tegra::FramebufferConfig> framebuffers,
                               const VideoCore::FrameCapture* capture) {
    SCOPE_EXIT {
        render_window.OnFrameDisplayed();
    };
    // Before waiting for a free display frame, also on the hidden-window path.
    scheduler.HandOverFence();
    scheduler.ReportBreakSites();

    if (Common::EarlyDone::on && RawPictureMoved(framebuffers)) [[unlikely]] {
        // The window keeps the picture shown last. The rest of the frame's end as usual.
        scheduler.Flush();
        gpu.RendererFrameEndNotify();
        rasterizer.TickFrame();
        return;
    }
    RenderAppletCaptureLayer(framebuffers);

    if (!render_window.IsShown()) {
        return;
    }

    RenderScreenshot(framebuffers, capture);
    Frame* frame = present_manager.GetRenderFrame();

    const HdrPresent output = UpdateHdrPresent();
    frame->color_space = output.color_space;

    scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Other);
    blit_swapchain.DrawToFrame(device, rasterizer, frame, framebuffers,
                              render_window.GetFramebufferLayout(),
                              present_manager.SwapchainImageCount(), output_format.format, output);

#ifdef HAS_LSFG
    if (output.IsHdr()) {
        frame_gen.Pause();
    } else {
        void(frame_gen.WantedGenerations(present_manager.MaxExtraFrames()));

        frame_gen.Process(device, frame, frame->image_format, GuestExtent(framebuffers));

        const size_t generated_frames = frame_gen.GeneratedFrameCount();
        for (size_t generation = 0; generation < generated_frames; ++generation) {
            Frame* generated = present_manager.GetRenderFrame();
            if (!blit_swapchain.PrepareFrame(device, generated, render_window.GetFramebufferLayout())) {
                // Both checkouts have reset fences. A raw device-idle failure need not
                // have latched a fault; cancel presentation rather than recycling them.
                if (!Common::HostFault::Latched()) {
                    Common::HostFault::Report(Common::HostFault::Kind::DriverError,
                                              "Failed to prepare generated presentation frame");
                }
                return;
            }
            frame_gen.GenerateInto(device, generated, generation);
            scheduler.Flush(*generated->render_ready);
            present_manager.Present(generated);
        }
    }
#endif

    scheduler.Flush(*frame->render_ready);

    present_manager.Present(frame);
#ifdef HAS_LSFG
    scheduler.DispatchWork();
#endif

    gpu.RendererFrameEndNotify();
    rasterizer.TickFrame();
}

bool RendererVulkan::RawPictureMoved(std::span<const Tegra::FramebufferConfig> framebuffers) {
    for (const Tegra::FramebufferConfig& framebuffer : framebuffers) {
        const Tegra::RawSpan now = Tegra::FindRawSpan(framebuffer, device_memory);
        if (now == framebuffer.raw ||
            rasterizer.AccelerateDisplay(framebuffer, framebuffer.address + framebuffer.offset, framebuffer.stride)) {
            continue; // the memory that was marked, or an image of ours
        }
        [[maybe_unused]] const u64 count = Common::EarlyDone::g_raw_present_moved.fetch_add(1);
#ifdef NX2_COH_DIAG
        if (count < 8) {
            LOG_WARNING(Render_Vulkan, "nx2early raw_present_moved: picture at device {:#x} marked at {:#x}+{:#x}, now {:#x}+{:#x}: "
                        "not read", framebuffer.address + framebuffer.offset, framebuffer.raw.offset, framebuffer.raw.size,
                        now.offset, now.size);
        }
#endif
        return true;
    }
    return false;
}

HdrPresent RendererVulkan::UpdateHdrPresent() {
    const auto& monitor = Common::DisplayHdrMonitor::Instance();
    const auto mode = EffectiveHdrMode();
    const u64 key = (monitor.Generation() << 8) | (u64{static_cast<u8>(mode)} << 4) |
                    static_cast<u8>(Settings::values.hdr_swapchain.GetValue());
    const u32 luminance_key = (u32{Settings::values.hdr_peak_luminance.GetValue()} << 16) |
                              Settings::values.hdr_reference_white.GetValue();
    if (key == output_format_key && luminance_key == output_luminance_key) {
        return {output_format.colorSpace, output_reference_white, output_peak};
    }
    output_format_key = key;
    output_luminance_key = luminance_key;
    const auto previous = output_format;
    output_format = ChooseOutputFormat(device.GetPhysical(), *surface);
    const auto told = CaptureHdrPresent();
    output_reference_white = told.reference_white;
    output_peak = told.peak;
    const auto screen = monitor.Current();
    LOG_INFO(Render_Vulkan, "HDR: setting {}{}, screen {}, picture {}",
             Settings::CanonicalizeEnum(Settings::values.hdr_mode.GetValue()),
             mode != Settings::values.hdr_mode.GetValue()
                 ? " (SDR for anti-aliasing, FSR/SGSR, a post-processing effect or frame generation)"
                 : "",
             !screen ? "unknown" : screen->hdr_enabled ? "HDR" : "SDR",
             output_format.colorSpace != VK_COLOR_SPACE_SRGB_NONLINEAR_KHR ? "HDR" : "SDR");
    if (previous.format != output_format.format ||
        previous.colorSpace != output_format.colorSpace) {
        if (output_format.colorSpace != VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            LOG_INFO(Render_Vulkan,
                     "HDR output: {} {}, reference white {} nits, peak {} nits. Anti-aliasing, "
                     "post-processing, upscaling filters and frame generation are off",
                     string_VkFormat(output_format.format),
                     string_VkColorSpaceKHR(output_format.colorSpace), output_reference_white,
                     output_peak);
        } else {
            LOG_INFO(Render_Vulkan, "HDR output: SDR {}", string_VkFormat(output_format.format));
        }
    }
    return {output_format.colorSpace, output_reference_white, output_peak};
}

HdrPresent RendererVulkan::CaptureHdrPresent() const {
    // The luminances the game was told (nx2:vi2 QueryDisplayHdrStatus / PaperWhite).
    const auto told = Common::ResolveHdrOutput(Common::DisplayHdrMonitor::Instance().Current(),
                                               Settings::HdrMode::On,
                                               Settings::values.hdr_peak_luminance.GetValue(),
                                               Settings::values.hdr_reference_white.GetValue());
    return {VK_COLOR_SPACE_SRGB_NONLINEAR_KHR, static_cast<f32>(told.reference_white),
            static_cast<f32>(told.peak_luminance)};
}

void RendererVulkan::Report() const {
    using namespace Common::Literals;
    const std::string vendor_name{device.GetVendorName()};
    const std::string model_name{device.GetModelName()};
    const std::string driver_version = GetDriverVersion(device);
    const std::string driver_name = fmt::format("{} {}", vendor_name, driver_version);

    const std::string api_version = GetReadableVersion(device.ApiVersion());

    const std::string extensions = BuildCommaSeparatedExtensions(device.GetAvailableExtensions());

    const auto available_vram = static_cast<f64>(device.GetDeviceLocalMemory()) / f64{1_GiB};

    LOG_INFO(Render_Vulkan, "Driver: {}", driver_name);
    LOG_INFO(Render_Vulkan, "Device: {}", model_name);
    LOG_INFO(Render_Vulkan, "Vulkan: {}", api_version);
    LOG_INFO(Render_Vulkan, "Available VRAM: {:.2f} GiB", available_vram);
}

vk::Buffer RendererVulkan::RenderToBuffer(std::span<const Tegra::FramebufferConfig> framebuffers,
                                          const Layout::FramebufferLayout& layout, VkFormat format,
                                          VkDeviceSize buffer_size) {
    auto frame = [&]() {
        Frame f{};
        f.image =
            CreateWrappedImage(memory_allocator, VkExtent2D{layout.width, layout.height}, format);
        f.image_view = CreateWrappedImageView(device, f.image, format);
        f.framebuffer = blit_capture.CreateFramebuffer(device, layout, *f.image_view, format);
        return f;
    }();

    if (!frame.framebuffer) [[unlikely]] {
        return {};
    }
    auto dst_buffer = CreateWrappedBuffer(memory_allocator, buffer_size, MemoryUsage::Download);
    blit_capture.DrawToFrame(device, rasterizer, &frame, framebuffers, layout, 1, format,
                             CaptureHdrPresent());

    VideoCommon::Nx2Perf::BreakSite nx2_site{VideoCommon::Nx2Perf::Counter::SiteRbScreen};
    scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Readback);
    scheduler.Record([src = *frame.image, dst = *dst_buffer,
                      extent = VkExtent3D{layout.width, layout.height, 1}](vk::CommandBuffer cmdbuf) {
        DownloadColorImage(cmdbuf, src, dst, extent);
    });

    // Ensure the copy is fully completed before saving the capture
    if (!scheduler.Finish()) [[unlikely]] {
        cancelled_captures.emplace_back(std::move(frame), std::move(dst_buffer));
        return {};
    }

    // Copy backing image data to the capture buffer
    dst_buffer.Invalidate();
    return dst_buffer;
}

void RendererVulkan::RenderScreenshot(std::span<const Tegra::FramebufferConfig> framebuffers,
                                      const VideoCore::FrameCapture* capture) {
    if (capture != nullptr) {
        const auto layers = Tegra::FilterLayerStack(
            framebuffers, Service::Nvnflinger::LayerStackId::Default, screenshot_layer_scratch);
        const auto& layout = capture->layout;
        const auto dst_buffer = RenderToBuffer(layers, layout, VK_FORMAT_B8G8R8A8_UNORM,
                                               layout.width * layout.height * 4);
        if (!dst_buffer) [[unlikely]] {
            return;
        }
        std::memcpy(capture->bits, dst_buffer.Mapped().data(), dst_buffer.Mapped().size());
        std::thread{capture->callback, false}.detach();
    }
    if (!renderer_settings.screenshot_requested) {
        return;
    }

    const auto screenshot_layers = Tegra::FilterLayerStack(
        framebuffers, renderer_settings.screenshot_layer_stack, screenshot_layer_scratch);

    const auto& layout{renderer_settings.screenshot_framebuffer_layout};
    const auto dst_buffer = RenderToBuffer(screenshot_layers, layout, VK_FORMAT_B8G8R8A8_UNORM,
                                           layout.width * layout.height * 4);

    if (!dst_buffer) [[unlikely]] {
        return;
    }
    std::memcpy(renderer_settings.screenshot_bits, dst_buffer.Mapped().data(),
                dst_buffer.Mapped().size());
    renderer_settings.screenshot_complete_callback(false);
    renderer_settings.screenshot_requested = false;
}

std::vector<u8> RendererVulkan::GetAppletCaptureBuffer() {
    using namespace VideoCore::Capture;

    std::vector<u8> out(VideoCore::Capture::TiledSize);

    if (!applet_frame.image) {
        return out;
    }
    if (!applet_frame.framebuffer) [[unlikely]] {
        return {};
    }

    auto dst_buffer =
        CreateWrappedBuffer(memory_allocator, VideoCore::Capture::TiledSize, MemoryUsage::Download);

    VideoCommon::Nx2Perf::BreakSite nx2_site{VideoCommon::Nx2Perf::Counter::SiteRbScreen};
    scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Readback);
    scheduler.Record([src = *applet_frame.image, dst = *dst_buffer](vk::CommandBuffer cmdbuf) {
        DownloadColorImage(cmdbuf, src, dst, CaptureImageExtent);
    });

    // Ensure the copy is fully completed before writing the capture
    if (!scheduler.Finish()) [[unlikely]] {
        cancelled_captures.emplace_back(Frame{}, std::move(dst_buffer));
        return {}; // A short capture tells VI not to write the shared slot.
    }

    // Swizzle image data to the capture buffer
    dst_buffer.Invalidate();
    Tegra::Texture::SwizzleTexture(out, dst_buffer.Mapped(), BytesPerPixel, LinearWidth,
                                   LinearHeight, LinearDepth, BlockHeight, BlockDepth);

    return out;
}

void RendererVulkan::RenderAppletCaptureLayer(
    std::span<const Tegra::FramebufferConfig> framebuffers) {
    const auto capture_layers = Tegra::FilterLayerStack(
        framebuffers, Service::Nvnflinger::LayerStackId::LastFrame, applet_capture_layers);

    if (capture_layers.empty())
        return;

    if (!applet_frame.image) {
        applet_frame.image = CreateWrappedImage(memory_allocator, CaptureImageSize, CaptureFormat);
        applet_frame.image_view = CreateWrappedImageView(device, applet_frame.image, CaptureFormat);
        applet_frame.framebuffer = blit_applet.CreateFramebuffer(device,
            VideoCore::Capture::Layout, *applet_frame.image_view, CaptureFormat);
    }

    if (!applet_frame.framebuffer) [[unlikely]] {
        return;
    }

    // The capture is drawn every frame. With one set of layer resources each frame waited for
    // the host GPU to finish the previous one; rotating through three lets the GPU thread stay
    // ahead like the swapchain blit does. When the host GPU is further behind, the next slot is
    // still in use: skip this update and keep the last capture instead of blocking on it.
    constexpr size_t CaptureResourceSets = 3;
    static_assert(CaptureResourceSets == std::tuple_size_v<decltype(applet_capture_ticks)>);
    u64& slot_tick = applet_capture_ticks[applet_capture_slot];
    if (slot_tick >= scheduler.CurrentTick()) {
        // The slot's work was never submitted (e.g. hidden window, no present flush): submit it,
        // or the slot would stay busy forever.
        scheduler.Flush();
    }
    if (!scheduler.IsFree(slot_tick)) {
        scheduler.GetMasterSemaphore().Refresh();
        if (!scheduler.IsFree(slot_tick)) {
            return;
        }
    }
    scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Other);
    blit_applet.DrawToFrame(device, rasterizer, &applet_frame, capture_layers, VideoCore::Capture::Layout,
                            CaptureResourceSets, CaptureFormat, CaptureHdrPresent());
    slot_tick = scheduler.CurrentTick();
    applet_capture_slot = (applet_capture_slot + 1) % CaptureResourceSets;
}

} // namespace Vulkan
