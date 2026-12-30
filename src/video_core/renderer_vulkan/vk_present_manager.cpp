// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <map>
#include <string_view>
#include <utility>

#include <fmt/format.h>

#include "common/nx2_frame_timeline.h"
#include "common/nx2_host_fault.h"
#include "common/display_clock.h"
#include "common/logging.h"
#include "common/display_hdr.h"
#include "common/settings.h"
#include "common/nx2_sched_class.h"
#include "common/thread.h"
#include "core/frontend/emu_window.h"
#ifdef HAS_LSFG
#include "video_core/renderer_vulkan/present/lsfg_common.h"
#endif
#include "video_core/nx2_perf_counters.h"
#include "video_core/renderer_vulkan/vk_present_manager.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_swapchain.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_surface.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {


namespace {

constexpr size_t MAX_FRAMES_IN_FLIGHT = 7;
constexpr u32 MAX_PRESENT_ATTEMPTS = 3;
#ifdef HAS_LSFG
static_assert(MAX_FRAMES_IN_FLIGHT <= LSFG_MAX_TARGETS);
#endif

bool CanStoreToFrame(const vk::PhysicalDevice& physical_device, VkFormat format) {
#ifdef HAS_LSFG
    const VkFormatProperties props{physical_device.GetFormatProperties(format)};
    return (props.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;
#else
    return false;
#endif
}

bool CanBlitToSwapchain(const vk::PhysicalDevice& physical_device, VkFormat format) {
    const VkFormatProperties props{physical_device.GetFormatProperties(format)};
    return (props.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT);
}

[[nodiscard]] VkImageSubresourceLayers MakeImageSubresourceLayers() {
    return VkImageSubresourceLayers{
        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .mipLevel = 0,
        .baseArrayLayer = 0,
        .layerCount = 1,
    };
}

[[nodiscard]] VkImageBlit MakeImageBlit(s32 frame_width, s32 frame_height, s32 swapchain_width,
                                        s32 swapchain_height) {
    return VkImageBlit{
        .srcSubresource = MakeImageSubresourceLayers(),
        .srcOffsets =
            {
                {
                    .x = 0,
                    .y = 0,
                    .z = 0,
                },
                {
                    .x = frame_width,
                    .y = frame_height,
                    .z = 1,
                },
            },
        .dstSubresource = MakeImageSubresourceLayers(),
        .dstOffsets =
            {
                {
                    .x = 0,
                    .y = 0,
                    .z = 0,
                },
                {
                    .x = swapchain_width,
                    .y = swapchain_height,
                    .z = 1,
                },
            },
    };
}

[[nodiscard]] VkImageCopy MakeImageCopy(u32 frame_width, u32 frame_height, u32 swapchain_width,
                                        u32 swapchain_height) {
    return VkImageCopy{
        .srcSubresource = MakeImageSubresourceLayers(),
        .srcOffset =
            {
                .x = 0,
                .y = 0,
                .z = 0,
            },
        .dstSubresource = MakeImageSubresourceLayers(),
        .dstOffset =
            {
                .x = 0,
                .y = 0,
                .z = 0,
            },
        .extent =
            {
                .width = (std::min)(frame_width, swapchain_width),
                .height = (std::min)(frame_height, swapchain_height),
                .depth = 1,
            },
    };
}

/// EDEN_NX2_PRESENT_FAULT=pre:N,post:M,drop:K (test; any part may be left out): every Nth frame
/// loses its surface once at the acquire, every Mth frame's present reports the loss (the
/// frame is still handed to the driver, which cannot take back a drawable), and every Kth frame
/// loses it at each attempt's acquire, so it is discarded. The counts are logged at shutdown:
/// every frame ends in exactly one copy submit or one discard.
namespace PresentFault {
std::atomic<u64> frames{}, submits{}, discards{}, retired{}, losses{};

struct Config {
    u64 pre{}, post{}, drop{};
};
const Config& Get() {
    static const Config config = [] {
        Config result;
        const char* const value = std::getenv("EDEN_NX2_PRESENT_FAULT");
        const std::string_view text{value != nullptr ? value : ""};
        if (const auto at = text.find("pre:"); at != text.npos) {
            result.pre = std::strtoull(text.data() + at + 4, nullptr, 10);
        }
        if (const auto at = text.find("post:"); at != text.npos) {
            result.post = std::strtoull(text.data() + at + 5, nullptr, 10);
        }
        if (const auto at = text.find("drop:"); at != text.npos) {
            result.drop = std::strtoull(text.data() + at + 5, nullptr, 10);
        }
        return result;
    }();
    return config;
}

/// True when this frame takes the fault after its submit; the fault before it is thrown here,
/// once per frame (the retry acquires again and goes on).
bool Inject(bool after_submit) {
    const Config& config = Get();
    const u64 frame = frames.load(std::memory_order_relaxed);
    if (after_submit) {
        return config.post != 0 && frame % config.post == 0;
    }
    static u64 last_frame{};
    if ((config.drop != 0 && frame % config.drop == 0) ||
        (config.pre != 0 && frame % config.pre == 0 && std::exchange(last_frame, frame) != frame)) {
        throw vk::Exception(VK_ERROR_SURFACE_LOST_KHR);
    }
    return false;
}

void Report() {
    if (Get().pre == 0 && Get().post == 0 && Get().drop == 0) {
        return;
    }
    LOG_INFO(Render_Vulkan,
             "present faults: frames {} copy submits {} discards {} retired after submit {} "
             "losses before submit {}",
             frames.load(), submits.load(), discards.load(), retired.load(), losses.load());
}
} // namespace PresentFault

// CLOCK_MONOTONIC_RAW ns, the clock of the nx2perf window bounds.
u64 MonoRawNs() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return static_cast<u64>(ts.tv_sec) * 1'000'000'000ULL + static_cast<u64>(ts.tv_nsec);
}

// How long before its target vblank a frame is handed to vkQueuePresentKHR:
// EDEN_NX2_VSYNC_LEAD_US, default half a refresh period (presents land mid-way between
// vblanks, as far as possible from the compositor's latch either side).
u64 PresentLeadNs(u64 period_ns) {
    static const u64 lead_ns = [] {
        const char* value = std::getenv("EDEN_NX2_VSYNC_LEAD_US");
        return value ? std::strtoull(value, nullptr, 10) * 1000 : u64{0};
    }();
    return lead_ns ? lead_ns : period_ns / 2;
}

/// Before the M5, Metal does not compress a texture that allows views in another format.
/// KosmicKrisp offers the sampler extension from the M5's GPU family on.
bool WantsLeanOutput(const Device& device) {
    const auto setting = Settings::values.output_image_compression.GetValue();
    return setting == Settings::OutputImageCompression::On ||
           (setting == Settings::OutputImageCompression::Auto && device.IsKosmicKrisp() &&
            !device.IsExtSamplerFilterMinmaxSupported());
}

/// Perf-window present records kept at most (census capped windows run 15-20k presents); the
/// buffer is reserved at the first record of the window, so it never grows inside it (1.5 MiB).
constexpr size_t MaxPresentRecords = 32768;

} // Anonymous namespace

PresentManager::PresentManager(const vk::Instance& instance_,
                               Core::Frontend::EmuWindow& render_window_,
                               const Device& device_,
                               MemoryAllocator& memory_allocator_,
                               Scheduler& scheduler_,
                               Swapchain& swapchain_,
                               vk::SurfaceKHR& surface_)
    : instance{instance_}
    , render_window{render_window_}
    , device{device_}
    , memory_allocator{memory_allocator_}
    , scheduler{scheduler_}
    , swapchain{swapchain_}
    , surface{surface_}
    , storage_supported{CanStoreToFrame(device.GetPhysical(), swapchain.GetImageFormat())}
    , lean_output{WantsLeanOutput(device)}
    , use_present_thread{Settings::values.async_presentation.GetValue()}
{
    SetImageCount();

    auto& dld = device.GetLogical();
    cmdpool = dld.CreateCommandPool({
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .pNext = nullptr,
        .flags =
            VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = device.GetGraphicsFamily(),
    });
    auto cmdbuffers = cmdpool.Allocate(image_count);

    frames.resize(image_count);
    for (u32 i = 0; i < frames.size(); i++) {
        Frame& frame = frames[i];
        frame.index = i;
        frame.cmdbuf = vk::CommandBuffer{cmdbuffers[i], device.GetDispatchLoader()};
        frame.render_ready = dld.CreateSemaphore({
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
        });
        frame.present_done = dld.CreateFence({
            .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            .pNext = nullptr,
            .flags = VK_FENCE_CREATE_SIGNALED_BIT,
        });
        frame.storage_capable = storage_supported;
        free_queue.push_back(&frame);
    }

    display_timing = device.IsGoogleDisplayTimingSupported();
    instrument = VideoCommon::Nx2Perf::enabled;
    present_wait = instrument && !display_timing && device.IsKhrPresentWaitSupported();
    Common::DisplayClock::SetTargetTimePresents(display_timing);
    static_cast<void>(Common::DisplayClock::Get()); // starts the display link early
    const char* lead_env = std::getenv("EDEN_NX2_VSYNC_LEAD_US");
    LOG_INFO(Render_Vulkan,
             "display pacing {}: target-time presents {}, shown-time source {}, lead {} "
             "(EDEN_NX2_VSYNC_LEAD_US)",
             Common::DisplayClock::PacingEnabled()
                 ? "on"
                 : "off (EDEN_NX2_VSYNC_PACING unset without target-time presents, or 0)",
             display_timing ? "VK_GOOGLE_display_timing" : "no (sleep to the target)",
             display_timing ? "VK_GOOGLE_display_timing"
                            : (present_wait ? "VK_KHR_present_wait" : "none"),
             lead_env ? fmt::format("{} us", lead_env) : std::string{"half a refresh period"});

    if (use_present_thread) {
        present_thread = std::jthread([this](std::stop_token token) {
            // A graphics fault ends the session, not the process: reported, and the loop goes
            // on taking frames (nobody may wait for this thread for ever) until it is stopped.
            while (!token.stop_requested()) {
                try {
                    PresentThread(token);
                    return;
                } catch (const std::exception& error) {
                    if (!Common::HostFault::ReportText(error.what())) {
                        throw;
                    }
                }
            }
        });
    }
    if (present_wait) {
        present_wait_thread =
            std::jthread([this](std::stop_token token) { PresentWaitThread(token); });
    }
}

PresentManager::~PresentManager() {
    // The counts are final once the present thread has ended its last frame.
    present_thread = {};
    PresentFault::Report();
}

Frame* PresentManager::GetRenderFrame() {

    // Wait for free presentation frames. After a host graphics fault presenting is cancelled
    // (Present, CopyToSwapchain): frames may never come back, and their fences may never be
    // signalled, so neither is waited for; a frame is handed out all the same, and what is
    // recorded into it is never submitted. (In slices: a wait that began before the fault.)
    constexpr auto Slice = std::chrono::milliseconds{50};
    std::unique_lock lock{free_mutex};
    while (!free_cv.wait_for(lock, Slice, [this] {
        return !free_queue.empty() || Common::HostFault::Latched();
    })) {
    }
    if (free_queue.empty()) {
        return &frames.front();
    }

    // Take the frame from the queue
    Frame* frame = free_queue.front();
    free_queue.pop_front();

    // Wait for the presentation to be finished so all frame resources are free
    constexpr u64 SliceNs = 50'000'000;
    VkResult done = VK_TIMEOUT;
    while ((done = frame->present_done.Wait(SliceNs)) == VK_TIMEOUT &&
           !Common::HostFault::Latched()) {
    }
    if (done == VK_SUCCESS) {
        frame->present_done.Reset();
    }
    frame->color_space = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;

    return frame;
}

void PresentManager::Present(Frame* frame) {
    if (Common::HostFault::Latched()) {
        // Cancelled: the frame's rendering was not submitted. Straight back to the free frames
        // (the scheduler's worker may be discarding its commands).
        std::scoped_lock lock{free_mutex};
        free_queue.push_back(frame);
        free_cv.notify_one();
        return;
    }
    if (use_present_thread) {
        scheduler.Record([this, frame](vk::CommandBuffer) {
            std::unique_lock lock{queue_mutex};
            present_queue.push_back(frame);
            frame_cv.notify_one();
        });
    } else {
        scheduler.WaitWorker();
        CopyToSwapchain(frame);
        free_queue.push_back(frame);
    }
}

size_t PresentManager::MaxExtraFrames() const {
    return image_count - 1;
}

bool PresentManager::NeedsStorage(const Frame* frame, bool required) const {
    return required && frame->storage_capable && !frame->storage_view;
}

VkFormat PresentManager::GetFrameImageFormat(VkFormat image_view_format) const {
    if (image_view_format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 ||
        image_view_format == VK_FORMAT_R16G16B16A16_SFLOAT) {
        return image_view_format;
    }
    // Render SDR through a UNORM view, but preserve the surface's transfer encoding for blits.
    return swapchain.GetSdrImageFormat();
}

void PresentManager::RecreateFrame(Frame* frame, u32 width, u32 height, VkFormat image_view_format,
                                   VkRenderPass rd, bool storage) {
    auto& dld = device.GetLogical();

    frame->width = width;
    frame->height = height;
    frame->format = image_view_format;
    frame->image_format = GetFrameImageFormat(image_view_format);
    frame->storage_capable = CanStoreToFrame(device.GetPhysical(), frame->image_format);

    const bool with_storage = storage && frame->storage_capable;
    VkImageUsageFlags storage_usage = 0;
    if (with_storage) {
        storage_usage = VK_IMAGE_USAGE_STORAGE_BIT;
    }

    // Nothing makes a view of it in another format, and frame generation does not write it.
    const bool lean = lean_output && frame->image_format == image_view_format && !with_storage;
    if (const std::pair flags{lean, with_storage}; logged_output != flags) {
        logged_output = flags;
        LOG_INFO(Render_Vulkan,
                 "Output image: {}, compression setting {}, format-view flag {}, shader-write "
                 "flag {}",
                 device.GetModelName(),
                 Settings::CanonicalizeEnum(Settings::values.output_image_compression.GetValue()),
                 lean ? "left out" : "set", with_storage ? "set" : "left out");
    }

    frame->image = VideoCommon::EntryCheck::HostOnly(VideoCommon::EntryCheck::Why::Present, memory_allocator.CreateImage({
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = nullptr,
        .flags = lean ? VkImageCreateFlags{}
                      : VkImageCreateFlags{VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                                           VK_IMAGE_CREATE_EXTENDED_USAGE_BIT},
        .imageType = VK_IMAGE_TYPE_2D,
        .format = frame->image_format,
        .extent =
            {
                .width = width,
                .height = height,
                .depth = 1,
            },
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | storage_usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    }));

    frame->image_view = dld.CreateImageView({
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .image = *frame->image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = image_view_format,
        .components =
            {
                .r = VK_COMPONENT_SWIZZLE_IDENTITY,
                .g = VK_COMPONENT_SWIZZLE_IDENTITY,
                .b = VK_COMPONENT_SWIZZLE_IDENTITY,
                .a = VK_COMPONENT_SWIZZLE_IDENTITY,
            },
        .subresourceRange =
            {
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
    });

    frame->storage_view = vk::ImageView{};
    if (with_storage) {
        frame->storage_view = dld.CreateImageView({
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .image = *frame->image,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = frame->image_format,
            .components =
                {
                    .r = VK_COMPONENT_SWIZZLE_IDENTITY,
                    .g = VK_COMPONENT_SWIZZLE_IDENTITY,
                    .b = VK_COMPONENT_SWIZZLE_IDENTITY,
                    .a = VK_COMPONENT_SWIZZLE_IDENTITY,
                },
            .subresourceRange =
                {
                    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                    .baseMipLevel = 0,
                    .levelCount = 1,
                    .baseArrayLayer = 0,
                    .layerCount = 1,
                },
        });
    }

    const VkImageView image_view{*frame->image_view};
    frame->framebuffer = dld.CreateFramebuffer({
        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .renderPass = rd,
        .attachmentCount = 1,
        .pAttachments = &image_view,
        .width = width,
        .height = height,
        .layers = 1,
    });
}

void PresentManager::WaitPresent() {
    if (!use_present_thread) {
        return;
    }

    // Wait for the present queue to be empty
    {
        std::unique_lock queue_lock{queue_mutex};
        frame_cv.wait(queue_lock, [this] { return present_queue.empty(); });
    }

    // The above condition will be satisfied when the last frame is taken from the queue.
    // To ensure that frame has been presented as well take hold of the swapchain
    // mutex.
    std::scoped_lock swapchain_lock{swapchain_mutex};
}

void PresentManager::PresentThread(std::stop_token token) {
    Common::SetCurrentThreadName("VulkanPresent");
    Common::SetCurrentThreadPriority(Common::ThreadPriority::High);
    Common::SetCurrentThreadToPerformanceCores();
    auto* const sched_slot =
        Common::SchedClass::Register(Common::SchedClass::Role::Present, "VulkanPresent");
    while (!token.stop_requested()) {
        Common::SchedClass::Tick(sched_slot);
        std::unique_lock lock{queue_mutex};
        // Wait for presentation frames
        frame_cv.wait(lock, token, [this] { return !present_queue.empty(); });
        if (!token.stop_requested()) {
            // Take the frame and notify anyone waiting
            Frame* frame = present_queue.front();
            present_queue.pop_front();
            frame_cv.notify_one();

            // By exchanging the lock ownership we take the swapchain lock
            // before the queue lock goes out of scope. This way the swapchain
            // lock in WaitPresent is guaranteed to occur after here.
            void(std::exchange(lock, std::unique_lock{swapchain_mutex}));
            CopyToSwapchain(frame);

            // Free the frame for reuse
            std::scoped_lock fl{free_mutex};
            free_queue.push_back(frame);
            free_cv.notify_one();
        }
    }
}

void PresentManager::UpdateHdrMetadata() {
    // The values the guest was told it renders for (nx2:vi2 QueryDisplayHdrStatus).
    const auto& monitor = Common::DisplayHdrMonitor::Instance();
    hdr_metadata_generation = monitor.Generation();
    const auto output = Common::ResolveHdrOutput(monitor.Current(), Settings::HdrMode::On,
                                                 Settings::values.hdr_peak_luminance.GetValue(),
                                                 Settings::values.hdr_reference_white.GetValue());
    swapchain.SetHdrMetadata(output.peak_luminance, output.reference_white);
}

// Returns false after discarding a frame the swapchain cannot take (no copy or blit from its
// format); creation exceptions propagate.
bool PresentManager::RecreateSwapchain(Frame* frame) {
    {
        // The present-wait thread may be waiting on the old swapchain.
        std::scoped_lock lock{wait_mutex};
        swapchain.Create(*surface, frame->width, frame->height, frame->format, frame->color_space);
    }
    SetImageCount();
    if (frame->color_space == VK_COLOR_SPACE_HDR10_ST2084_EXT) {
        UpdateHdrMetadata();
    }
    ConfigureTransfer(frame);
    if (transfer_mode != TransferMode::Unsupported) {
        return true;
    }
    DiscardFrame(frame);
    return false;
}

void PresentManager::ConfigureTransfer(const Frame* frame) {
    transfer_source_format = frame->image_format;
    transfer_mode = TransferMode::Unsupported;
    if (frame->image_format == GetFrameImageFormat(frame->format)) {
        if (CanBlitToSwapchain(device.GetPhysical(), swapchain.GetImageFormat()) &&
            (device.GetPhysical().GetFormatProperties(frame->image_format).optimalTilingFeatures &
             VK_FORMAT_FEATURE_BLIT_SRC_BIT) != 0) {
            transfer_mode = TransferMode::Blit;
        } else if (frame->image_format == swapchain.GetImageFormat()) {
            transfer_mode = TransferMode::Copy;
        }
    }
}

void PresentManager::SetImageCount() {
    // We cannot have more than 7 images in flight at any given time.
    // FRAMES_IN_FLIGHT is 8, and the cache TICKS_TO_DESTROY is 8.
    // Mali drivers will give us 6.
#ifdef HAS_LSFG
    const size_t generations = Settings::FrameGenMaxGenerations();
    const size_t queued_composites = Settings::values.frame_gen_queue_target.GetValue() + 1;
    image_count =
        std::clamp<size_t>((generations + 1) * queued_composites, swapchain.GetImageCount(),
                           MAX_FRAMES_IN_FLIGHT);
#else
    image_count = std::min<size_t>(swapchain.GetImageCount(), MAX_FRAMES_IN_FLIGHT);
#endif
    swapchain_image_count = swapchain.GetImageCount();
    swapchain_image_format = swapchain.GetImageFormat();
}

void PresentManager::DiscardFrame(Frame* frame) {
    static constexpr VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    const VkSemaphore render_ready = *frame->render_ready;
    const VkSubmitInfo submit_info{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .pNext = nullptr,
        .waitSemaphoreCount = 1U,
        .pWaitSemaphores = &render_ready,
        .pWaitDstStageMask = &wait_stage,
        .commandBufferCount = 0U,
        .pCommandBuffers = nullptr,
        .signalSemaphoreCount = 0U,
        .pSignalSemaphores = nullptr,
    };

    std::scoped_lock submit_lock{scheduler.submit_mutex};
    void(device.GetGraphicsQueue().Submit(submit_info, *frame->present_done));
}

void PresentManager::CopyToSwapchain(Frame* frame) {
    if (Common::HostFault::Latched()) {
        // Cancelled: its copy would wait on a render_ready semaphore nothing signals now.
        return;
    }
    bool requires_recreation = false;
    PresentFault::frames.fetch_add(1, std::memory_order_relaxed);

    for (u32 attempt = 0; attempt < MAX_PRESENT_ATTEMPTS; ++attempt) {
        // Set once the frame's copy is queued. That submit waits on the frame's render_ready
        // semaphore and signals its present_done fence, each once: the frame is retired by it,
        // and a second submit or a discard would wait on a semaphore nothing signals again.
        bool submitted = false;
        try {
            // Recreate surface and swapchain if needed.
            if (requires_recreation) {
#ifdef __ANDROID__
                surface = CreateSurface(instance, render_window.GetWindowInfo());
#endif
                if (!RecreateSwapchain(frame)) {
                    return;
                }
            }

            // Draw to swapchain.
            return CopyToSwapchainImpl(frame, submitted);
        } catch (const vk::Exception& except) {
            if (except.GetResult() != VK_ERROR_SURFACE_LOST_KHR) {
                throw;
            }
            if (submitted) {
                // Only the present was lost: the next frame recreates the swapchain before it
                // acquires, and takes this present's id, so the records' ids stay dense.
                swapchain.MarkOutDated();
                --present_seq;
                PresentFault::retired.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            PresentFault::losses.fetch_add(1, std::memory_order_relaxed);
            requires_recreation = true;
        }
    }

    PresentFault::discards.fetch_add(1, std::memory_order_relaxed);
    DiscardFrame(frame);
}

void PresentManager::CopyToSwapchainImpl(Frame* frame, bool& submitted) {
    const u64 ready_ns = Common::DisplayClock::NowNs();

    // Recreate for size changes, SDR/HDR10/scRGB transitions, or a suboptimal swapchain.
    // Also when the previous present reported out of date: don't acquire from it.
    const bool is_suboptimal = swapchain.NeedsRecreation() || swapchain.IsOutDated();
    const bool size_changed =
        swapchain.GetWidth() != frame->width || swapchain.GetHeight() != frame->height;
    const bool format_changed = swapchain.GetRequestedFormat() != frame->format;
    const bool color_space_changed = swapchain.GetRequestedColorSpace() != frame->color_space;
    if (is_suboptimal || size_changed || format_changed || color_space_changed) {
        if (!RecreateSwapchain(frame)) {
            return;
        }
    } else if (frame->color_space == VK_COLOR_SPACE_HDR10_ST2084_EXT &&
               Common::DisplayHdrMonitor::Instance().Generation() != hdr_metadata_generation) {
        // A new calibration or peak while HDR stays on: the game tone maps to the new peak.
        UpdateHdrMetadata();
    }

    // Queued SDR frames can retain an older underlying format after surface recreation.
    if (transfer_source_format != frame->image_format) {
        ConfigureTransfer(frame);
    }
    if (transfer_mode == TransferMode::Unsupported) {
        DiscardFrame(frame);
        return;
    }

    PresentFault::Inject(false);
    while (swapchain.AcquireNextImage(!use_present_thread)) {
        if (!RecreateSwapchain(frame)) {
            return;
        }
    }

    const vk::CommandBuffer cmdbuf{frame->cmdbuf};
    cmdbuf.Begin({
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .pNext = nullptr,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        .pInheritanceInfo = nullptr,
    });

    const VkImage image{swapchain.CurrentImage()};
    const VkExtent2D extent = swapchain.GetExtent();
    const std::array pre_barriers{
        VkImageMemoryBarrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = 0,
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image,
            .subresourceRange{
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = VK_REMAINING_ARRAY_LAYERS,
            },
        },
        VkImageMemoryBarrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = *frame->image,
            .subresourceRange{
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = VK_REMAINING_ARRAY_LAYERS,
            },
        },
    };
    const std::array post_barriers{
        VkImageMemoryBarrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image,
            .subresourceRange{
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = VK_REMAINING_ARRAY_LAYERS,
            },
        },
        VkImageMemoryBarrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
            .dstAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = *frame->image,
            .subresourceRange{
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = VK_REMAINING_ARRAY_LAYERS,
            },
        },
    };

    cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER, VK_PIPELINE_STAGE_TRANSFER_BIT, {},
                           {}, {}, pre_barriers);

    if (transfer_mode == TransferMode::Blit) {
        cmdbuf.BlitImage(*frame->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, image,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         MakeImageBlit(frame->width, frame->height, extent.width, extent.height),
                         VK_FILTER_LINEAR);
    } else {
        cmdbuf.CopyImage(*frame->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, image,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         MakeImageCopy(frame->width, frame->height, extent.width, extent.height));
    }

    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT, {},
                           {}, {}, post_barriers);

    cmdbuf.End();

    const VkSemaphore present_semaphore = swapchain.CurrentPresentSemaphore();
    const VkSemaphore render_semaphore = swapchain.CurrentRenderSemaphore();
    const std::array wait_semaphores = {present_semaphore, *frame->render_ready};

    static constexpr std::array<VkPipelineStageFlags, 2> wait_stage_masks{
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
    };

    const VkSubmitInfo submit_info{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .pNext = nullptr,
        .waitSemaphoreCount = 2U,
        .pWaitSemaphores = wait_semaphores.data(),
        .pWaitDstStageMask = wait_stage_masks.data(),
        .commandBufferCount = 1,
        .pCommandBuffers = cmdbuf.address(),
        .signalSemaphoreCount = 1U,
        .pSignalSemaphores = &render_semaphore,
    };

    // Submit the image copy/blit to the swapchain
    {
        std::scoped_lock submit_lock{scheduler.submit_mutex};
        // (A lost device comes back from SubmitResult as success, reported: see the scheduler.)
        switch (const VkResult result = device.SubmitResult(
                    device.GetGraphicsQueue().Submit(submit_info, *frame->present_done))) {
        case VK_SUCCESS:
            break;
        case VK_ERROR_DEVICE_LOST:
            device.ReportLoss();
            [[fallthrough]];
        default:
            vk::Check(result);
            break;
        }
    }
    submitted = true;
    PresentFault::submits.fetch_add(1, std::memory_order_relaxed);

    u32 queued = 0;
    {
        std::scoped_lock lock{queue_mutex};
        queued = static_cast<u32>(present_queue.size());
    }
    const u64 target_ns = PaceToDisplay(Common::DisplayClock::NowNs(), queued != 0);
    const u64 seq = ++present_seq;

    // Present: at the target time where the driver supports it (VK_GOOGLE_display_timing),
    // with an id for the shown-time instrumentation. The time asked for is a quarter period
    // before the target vblank: exactly on it, an estimate a little early on the compositor's
    // side shows the frame a vblank late.
    VkPresentTimeGOOGLE present_time{
        .presentID = static_cast<u32>(seq),
        .desiredPresentTime = target_ns ? target_ns - target_period_ns / 4 : 0,
    };
    const VkPresentTimesInfoGOOGLE present_times{
        .sType = VK_STRUCTURE_TYPE_PRESENT_TIMES_INFO_GOOGLE,
        .pNext = nullptr,
        .swapchainCount = 1,
        .pTimes = &present_time,
    };
    const VkPresentIdKHR present_id{
        .sType = VK_STRUCTURE_TYPE_PRESENT_ID_KHR,
        .pNext = nullptr,
        .swapchainCount = 1,
        .pPresentIds = &seq,
    };
    const void* next = nullptr;
    if (display_timing) {
        next = &present_times;
    } else if (present_wait) {
        next = &present_id;
    }
    const u64 present_ns = Common::DisplayClock::NowNs();
    swapchain.Present(render_semaphore, next);
    if (PresentFault::Inject(true)) {
        throw vk::Exception(VK_ERROR_SURFACE_LOST_KHR);
    }
    Common::FrameTimeline::Record(Common::FrameTimeline::Ev::HostPresent, seq, queued);

    if (instrument && !records_reported &&
        RecordPresent(seq, ready_ns, present_ns, target_ns, queued)) {
        if (present_wait) {
            std::scoped_lock lock{wait_queue_mutex};
            wait_queue.emplace_back(swapchain.Handle(), seq);
            wait_cv.notify_one();
        }
    }
}

u64 PresentManager::PaceToDisplay(u64 now, bool behind) {
    namespace Clock = Common::DisplayClock;
    if (!Clock::PacingEnabled() || !swapchain.IsVsynced() ||
        !Settings::values.use_speed_limit.GetValue() || Settings::SpeedLimit() == 0) {
        last_target_ns = 0;
        return 0;
    }
    // The guest's frame interval (its present's swap interval and rate, x speed): a 30 fps title
    // gets every 2nd (4th at 120 Hz) vblank instead of 60 Hz slots.
    const u64 interval = Clock::GuestFrameIntervalNs(Settings::SpeedLimit());
    const Clock::Grid grid = Clock::Get();
    const Clock::Cadence cadence = Clock::CadenceFor(grid, interval);
    const u64 lead = PresentLeadNs(grid.period_ns);

    // The first vblank this frame can still make, and never the previous frame's. The previous
    // target sits on an older snapshot of the grid (phase and period move by nanoseconds between
    // vblank reports): bound by half a period past it, so the next vblank still counts.
    u64 earliest = now + lead;
    if (last_target_ns != 0) {
        earliest = (std::max)(earliest, last_target_ns + (grid.from_display ? grid.period_ns / 2
                                                                            : grid.period_ns));
    }
    if (grid.from_display) {
        earliest = Clock::NextVblank(grid, earliest);
    }
    u64 target = earliest;
    u64 ideal = earliest;
    target_period_ns = grid.period_ns;
    if (last_target_ns != 0) {
        // Unlocked (60 fps at 144 Hz), the cadence runs on in unrounded time: from the rounded
        // targets the rounding would add up and every frame would be late.
        const u64 cadence_ideal =
            (cadence.locked ? last_target_ns : last_ideal_ns) + cadence.tick_ns;
        const u64 cadence_target =
            grid.from_display ? Clock::NearestVblank(grid, cadence_ideal) : cadence_ideal;
        // Lateness moves the cadence later; latency comes back only through catch-ups (a
        // frame queued behind). Stepping back after a run of slack frames measured worse:
        // the next late frame slipped again, a 1- and a 3-vblank frame each time.
        if (cadence_target < earliest) {
            ++slips; // late: shown at the first vblank still reachable
        } else if (behind && cadence_target > earliest) {
            ++catchups; // a frame queued behind this one: give back a vblank of latency
        } else {
            target = cadence_target;
            ideal = cadence_ideal;
        }
    }
    last_target_ns = target;
    last_ideal_ns = ideal;
    Clock::SleepUntil(target > lead ? target - lead : 0);
    return target;
}

bool PresentManager::RecordPresent(u64 seq, u64 ready_ns, u64 present_ns, u64 target_ns,
                                   u32 queued) {
    namespace Perf = VideoCommon::Nx2Perf;
    const u64 begin = Perf::window_begin_ns.load(std::memory_order_acquire);
    const u64 end = Perf::window_end_ns.load(std::memory_order_acquire);
    if (records_reported || begin == 0) {
        return false;
    }
    const u64 mono = MonoRawNs();
    // Bounded in case the window never ends.
    const bool recorded = (end == 0 || mono <= end) && records.size() < MaxPresentRecords;
    if (recorded) {
        std::scoped_lock lock{records_mutex};
        if (records.capacity() < MaxPresentRecords) {
            records.reserve(MaxPresentRecords);
        }
        records.push_back({seq, ready_ns, present_ns, target_ns, 0, queued});
    }
    if (display_timing) {
        PollPresentTimes();
    }
    // Shown times arrive a few frames late: report 250 ms after the window.
    if (end != 0 && mono > end + 250'000'000ULL) {
        ReportPresents();
    }
    return recorded;
}

void PresentManager::PollPresentTimes() {
    const auto& dld = device.GetDispatchLoader();
    if (!dld.vkGetPastPresentationTimingGOOGLE) {
        return;
    }
    const VkDevice dev = *device.GetLogical();
    std::array<VkPastPresentationTimingGOOGLE, 64> timings{};
    u32 count = static_cast<u32>(timings.size());
    const VkResult result =
        dld.vkGetPastPresentationTimingGOOGLE(dev, swapchain.Handle(), &count, timings.data());
    ++google_feed.polls;
    if (result != VK_SUCCESS && result != VK_INCOMPLETE) {
        ++google_feed.errors;
        google_feed.last_error = static_cast<s32>(result);
        return;
    }
    google_feed.timings += count;
    for (u32 i = 0; i < count; ++i) {
        if (timings[i].actualPresentTime == 0) {
            ++google_feed.zero;
        }
        if (!SetShownTime(timings[i].presentID, timings[i].actualPresentTime)) {
            ++google_feed.unmatched;
        }
    }
}

bool PresentManager::SetShownTime(u64 seq, u64 shown_ns) {
    std::scoped_lock lock{records_mutex};
    if (records.empty() || seq < records.front().seq) {
        return false;
    }
    // Ids are dense from the first record's on: index straight in, check the id.
    const u64 index = seq - records.front().seq;
    if (index < records.size() && records[index].seq == seq) {
        records[index].shown_ns = shown_ns;
        return true;
    }
    return false;
}

void PresentManager::ReportPresents() {
    std::scoped_lock lock{records_mutex};
    records_reported = true;
    const auto grid = Common::DisplayClock::Get();
    const auto cadence = Common::DisplayClock::CadenceFor(
        grid, Settings::SpeedLimit() ? 100'000'000'000ULL / 60 / Settings::SpeedLimit()
                                     : 1'000'000'000ULL / 60);
    std::map<u64, u64> histogram; // on-screen interval in vblanks -> count
    u64 shown = 0, previous = 0;
    for (const PresentRecord& r : records) {
        std::fprintf(stderr,
                     "nx2perf vsync_host seq=%llu ready_ns=%llu present_ns=%llu target_ns=%llu "
                     "shown_ns=%llu queued=%u\n",
                     static_cast<unsigned long long>(r.seq), static_cast<unsigned long long>(r.ready_ns),
                     static_cast<unsigned long long>(r.present_ns),
                     static_cast<unsigned long long>(r.target_ns),
                     static_cast<unsigned long long>(r.shown_ns), r.queued);
        if (r.shown_ns == 0) {
            continue;
        }
        ++shown;
        if (previous != 0 && r.shown_ns > previous) {
            ++histogram[(r.shown_ns - previous + grid.period_ns / 2) / grid.period_ns];
        }
        previous = r.shown_ns;
    }
    fmt::memory_buffer hist;
    for (const auto& [vblanks, count] : histogram) {
        fmt::format_to(std::back_inserter(hist), "{}{}:{}", hist.size() ? "," : "", vblanks, count);
    }
    // The source is named only when it delivered shown times: a google source that returned
    // none read as a histogram of nothing.
    const char* shown_source = "none";
    if (shown != 0) {
        shown_source = display_timing ? "google" : (present_wait ? "present_wait" : "none");
    }
    std::string google;
    if (display_timing) {
        google = fmt::format(" google_polls={} google_errors={} google_last_error={} "
                             "google_timings={} google_zero={} google_unmatched={}",
                             google_feed.polls, google_feed.errors, google_feed.last_error,
                             google_feed.timings, google_feed.zero, google_feed.unmatched);
    }
    const std::string summary = fmt::format(
        "nx2perf vsync_summary period_ns={} hz={:.3f} display={} stride={} locked={} lead_ns={} "
        "pacing={} target_time={} shown_source={} presents={} shown={} slips={} catchups={} "
        "hist={}{}\n",
        grid.period_ns, 1e9 / static_cast<double>(grid.period_ns), grid.from_display ? 1 : 0,
        cadence.stride, cadence.locked ? 1 : 0, PresentLeadNs(grid.period_ns),
        Common::DisplayClock::PacingEnabled() ? 1 : 0, display_timing ? 1 : 0, shown_source,
        records.size(), shown, slips, catchups, fmt::to_string(hist), google);
    std::fwrite(summary.data(), 1, summary.size(), stderr);
    records.clear();
}

void PresentManager::PresentWaitThread(std::stop_token token) {
    Common::SetCurrentThreadName("VulkanPresentWait");
    const auto& dld = device.GetDispatchLoader();
    const VkDevice dev = *device.GetLogical();
    while (!token.stop_requested()) {
        std::pair<VkSwapchainKHR, u64> entry;
        {
            std::unique_lock lock{wait_queue_mutex};
            wait_cv.wait(lock, token, [this] { return !wait_queue.empty(); });
            if (token.stop_requested()) {
                return;
            }
            entry = wait_queue.front();
            wait_queue.pop_front();
        }
        std::scoped_lock lock{wait_mutex};
        if (entry.first != swapchain.Handle() || !dld.vkWaitForPresentKHR) {
            continue;
        }
        if (dld.vkWaitForPresentKHR(dev, entry.first, entry.second, 100'000'000ULL) == VK_SUCCESS) {
            SetShownTime(entry.second, Common::DisplayClock::NowNs());
        }
    }
}

} // namespace Vulkan
