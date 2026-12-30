// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>
#include <boost/container/deque.hpp>

#include "common/common_types.h"
#include "common/polyfill_thread.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Core::Frontend {
class EmuWindow;
} // namespace Core::Frontend

namespace Vulkan {

class Device;
class Scheduler;
class Swapchain;

struct Frame {
    u32 width;
    u32 height;
    u32 index;
    // Requested presentation view format and underlying image format may differ for SDR.
    VkFormat format{VK_FORMAT_UNDEFINED};
    VkFormat image_format{VK_FORMAT_UNDEFINED};
    VkColorSpaceKHR color_space{VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
    vk::Image image;
    vk::ImageView image_view;
    vk::ImageView storage_view;
    vk::Framebuffer framebuffer;
    vk::CommandBuffer cmdbuf;
    vk::Semaphore render_ready;
    vk::Fence present_done;
    bool storage_capable{};
};

class PresentManager {
public:
    PresentManager(const vk::Instance& instance,
                   Core::Frontend::EmuWindow& render_window,
                   const Device& device,
                   MemoryAllocator& memory_allocator,
                   Scheduler& scheduler,
                   Swapchain& swapchain,
                   vk::SurfaceKHR& surface);
    ~PresentManager();

    /// Returns the last used presentation frame
    Frame* GetRenderFrame();

    /// Pushes a frame for presentation
    void Present(Frame* frame);

    /// Recreates the present frame to match the provided parameters
    void RecreateFrame(Frame* frame, u32 width, u32 height, VkFormat image_view_format,
                       VkRenderPass rd, bool storage);

    [[nodiscard]] bool NeedsStorage(const Frame* frame, bool required) const;

    /// Selects the backing image format, preserving the cached SDR format or explicit HDR format.
    [[nodiscard]] VkFormat GetFrameImageFormat(VkFormat image_view_format) const;

    /// Waits for the present thread to finish presenting all queued frames.
    void WaitPresent();

    /// How many additional frames can be queued without stalling the render thread
    [[nodiscard]] size_t MaxExtraFrames() const;

    [[nodiscard]] std::size_t SwapchainImageCount() const { return swapchain_image_count; }
    [[nodiscard]] VkFormat SwapchainImageFormat() const { return swapchain_image_format; }

private:
    enum class TransferMode { Unsupported, Copy, Blit };

    void PresentThread(std::stop_token token);

    void CopyToSwapchain(Frame* frame);

    void CopyToSwapchainImpl(Frame* frame, bool& submitted);

    // Returns false after discarding the frame if creation or transfer cannot proceed.
    bool RecreateSwapchain(Frame* frame);

    /// Caches a copy, blit, or unsupported transfer decision for this frame and active swapchain.
    void ConfigureTransfer(const Frame* frame);

    void DiscardFrame(Frame* frame);

    /// Sends the HDR10 metadata of the monitor's current state to an HDR10 swapchain.
    void UpdateHdrMetadata();

    void SetImageCount();

    /// Display pacing: picks the vblank this frame is shown at (the previous frame's plus the
    /// frame cadence, or the first one still reachable) and sleeps until shortly before it.
    /// `behind`: another frame is already queued behind this one. Returns the target vblank
    /// (Common::DisplayClock ns), 0 to present at once.
    u64 PaceToDisplay(u64 now, bool behind);

    /// Perf window instrumentation (EDEN_NX2_PERF_TRIGGER): per present, when the present
    /// thread took the frame, its target vblank, the vkQueuePresentKHR call and the time it was
    /// shown (VK_GOOGLE_display_timing, else when VK_KHR_present_wait returned); printed as
    /// `nx2perf vsync_host` lines and a `nx2perf vsync_summary` after the window.
    /// Returns true if the present was recorded (inside the window).
    bool RecordPresent(u64 seq, u64 ready_ns, u64 present_ns, u64 target_ns, u32 queued);
    void PollPresentTimes();
    /// False if no record has the id.
    bool SetShownTime(u64 seq, u64 shown_ns);
    void ReportPresents();
    void PresentWaitThread(std::stop_token token);

private:
    const vk::Instance& instance;
    Core::Frontend::EmuWindow& render_window;
    const Device& device;
    MemoryAllocator& memory_allocator;
    Scheduler& scheduler;
    Swapchain& swapchain;
    vk::SurfaceKHR& surface;
    vk::CommandPool cmdpool;
    std::vector<Frame> frames;
    boost::container::deque<Frame*> present_queue;
    boost::container::deque<Frame*> free_queue;
    std::condition_variable_any frame_cv;
    std::condition_variable free_cv;
    std::mutex swapchain_mutex;
    std::mutex queue_mutex;
    std::mutex free_mutex;

    // Display pacing (present thread).
    u64 last_target_ns{};
    u64 last_ideal_ns{}; ///< The last target before rounding to a vblank.
    u64 present_seq{};
    u64 slips{};    ///< Frames that missed their cadence vblank.
    u64 catchups{}; ///< Frames shown early because another one was already queued behind them.
    u64 target_period_ns{}; ///< Refresh period of the grid the last target was picked on.
    bool display_timing{}; ///< VK_GOOGLE_display_timing: present at the target, actual times
    bool present_wait{};   ///< VK_KHR_present_wait instrumentation (no display timing)
    bool instrument{};

    struct PresentRecord {
        u64 seq;
        u64 ready_ns;
        u64 present_ns;
        u64 target_ns;
        u64 shown_ns;
        u32 queued;
    };
    std::mutex records_mutex;
    std::vector<PresentRecord> records;
    bool records_reported{};
    /// VK_GOOGLE_display_timing feed in the window, printed with the summary: no shown times
    /// came back from it so far (shown=0), and these say at which step they get lost.
    struct GoogleFeed {
        u64 polls;     ///< vkGetPastPresentationTimingGOOGLE calls
        u64 errors;    ///< of those, failed (not VK_SUCCESS or VK_INCOMPLETE)
        s32 last_error;
        u64 timings;   ///< timings returned
        u64 zero;      ///< of those, with actualPresentTime 0
        u64 unmatched; ///< of those, with an id no record has
    } google_feed{};

    std::mutex wait_mutex; ///< Held while waiting on the swapchain and while recreating it.
    std::mutex wait_queue_mutex;
    std::condition_variable_any wait_cv;
    boost::container::deque<std::pair<VkSwapchainKHR, u64>> wait_queue;

    std::jthread present_thread;
    std::jthread present_wait_thread;
    VkFormat transfer_source_format{VK_FORMAT_UNDEFINED};
    TransferMode transfer_mode{TransferMode::Unsupported};
    u64 hdr_metadata_generation{}; ///< DisplayHdrMonitor generation of the metadata sent
    bool storage_supported;
    bool lean_output; ///< Settings::values.output_image_compression, for this Mac
    std::optional<std::pair<bool, bool>> logged_output; ///< Last logged: lean, shader write
    bool use_present_thread;
    std::atomic<std::size_t> image_count{};
    std::atomic<std::size_t> swapchain_image_count{};
    std::atomic<VkFormat> swapchain_image_format{};
};

} // namespace Vulkan
