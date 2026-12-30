// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <functional>
#include <optional>
#include <span>
#include <vector>

#include "common/settings.h"
#include "video_core/renderer_vulkan/vk_compute_pass.h"
#include "video_core/surface.h"
#include "video_core/texture_cache/nx2_move.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

/// One dispatch of host_shaders/nx2_move.comp: its push constants.
struct MovePush {
    struct Side {
        u32 base;
        u32 pitch;
        u32 width;
        u32 rows;
        u32 blocks;
        u32 at;
        u32 layout;
    };
    Side from;
    Side to;
    u32 size;
    u32 up;
    u32 shift;
};
static_assert(sizeof(MovePush) == 68);

class MovePass final : public ComputePass {
public:
    explicit MovePass(const Device& device, Scheduler& scheduler, DescriptorPool& descriptor_pool);
    /// On the scheduler's thread, inside a recorded command.
    void Dispatch(vk::CommandBuffer cmdbuf, VkBuffer from, VkBuffer to, const MovePush& push);
};

/// The copies of one batch as Vulkan commands: all reads of images, a barrier, the dispatches, a
/// barrier, all writes of images. So every source is read before anything is written.
struct MoveCommands {
    using Dispatcher = std::function<void(vk::CommandBuffer, VkBuffer, VkBuffer, const MovePush&)>;
    struct Group {
        VkImage from;
        VkImage to;
        u32 first;
        u32 count;
    };
    struct Dispatch {
        VkBuffer from; ///< null: the temporary one
        VkBuffer to;
        MovePush push;
        bool after{}; ///< It reads what the dispatches before it wrote
    };
    struct Keep {
        VkBuffer buffer;
        VkBufferCopy copy;
    };
    struct Fresh {
        VkImage image;
        VkImageAspectFlags aspect;
    };
    std::vector<Group> read_groups;    ///< image to buffer (to: null)
    std::vector<Group> write_groups;   ///< buffer to image (from: null)
    std::vector<Group> direct_groups;  ///< image to image
    std::vector<VkBufferImageCopy> reads;
    std::vector<VkBufferImageCopy> writes;
    std::vector<VkImageCopy> directs;
    std::vector<Fresh> fresh;         ///< targets that have no layout yet
    std::vector<Keep> keeps;          ///< of buffers that are read and written in the batch
    std::vector<Dispatch> dispatches;
    u64 buffer_bytes{};

    struct View {
        VkImage image;
        VkImageAspectFlags aspect;
        bool fresh;      ///< nothing was ever recorded into it
        VkBuffer buffer; ///< a buffer copy, or a save's staging buffer, instead of an image
    };
    /// From a plan. `views` by index of its shapes.
    void Make(const VideoCommon::Move::Plan& plan, std::span<const VideoCommon::Move::Shape> shapes,
              std::span<const VideoCommon::Move::Run> runs, std::span<const View> views,
              const Settings::ResolutionScalingInfo& resolution);
    [[nodiscard]] bool Empty() const noexcept {
        return write_groups.empty() && direct_groups.empty() && dispatches.empty();
    }
    /// `start` of the temporary buffer
    void Record(vk::CommandBuffer cmdbuf, VkBuffer buffer, u64 start, const Dispatcher& dispatch) const;

private:
    struct Box;
    void MakeDispatches(const VideoCommon::Move::Plan& plan,
                        std::span<const VideoCommon::Move::Shape> shapes,
                        std::span<const VideoCommon::Move::Run> runs, std::span<const View> views,
                        const Settings::ResolutionScalingInfo& resolution);
};

/// A view of guest memory a batch reads or writes.
struct MoveView {
    Image* image{};
    /// Instead: guest bytes in a buffer, from `offset` on
    VkBuffer buffer{};
    u64 offset{};
    u64 size{};
    /// ... or the rows of an image under way to memory, as Image::DownloadMemory lays them down
    /// with FullDownloadCopies. Read only.
    const VideoCommon::ImageInfo* save{};
    /// Of an image whose memory comes tile by tile: the caller has asked for every run that its tiles are there (Image::MissingTiles). Else a
    /// layer with only some of them takes part in nothing.
    bool tiles_asked{};
};

/// Carries bytes between the host images of guest memory, by order of whoever keeps the book
/// (nx2_move.h). It asks nobody who is newest, and it neither emits, marks nor waits.
class Mover {
public:
    explicit Mover(const Device& device, Scheduler& scheduler, MemoryAllocator& memory_allocator,
                   const Settings::ResolutionScalingInfo& resolution);

    /// Builds the compute way's pipeline. Without it the runs that need it are refused.
    void Prepare(DescriptorPool& descriptor_pool);

    struct Receipt {
        std::span<const VideoCommon::Move::Result> runs; ///< until the next Go
        u64 tick{};        ///< the command buffer that has the copies; 0: nothing was recorded
        bool ended_pass{}; ///< a render pass was open and had to end, or a clear became one
        u32 direct{};      ///< rectangles copied image to image
        u32 buffered{};    ///< ... and over the buffer
        u32 dispatches{};
    };
    /// Plans and records all runs in one step, outside a render pass: nothing can leave between the
    /// two. Runs that are refused are not touched; the others are carried whole. Images and
    /// buffers live as for any other copy recorded now: a save's staging buffer is given back with
    /// the tick of that moment (StagingBufferPool::FreeDeferred), which is not before this one.
    /// An image that does not belong to the texture cache (its deleted images stay for 8 pictures,
    /// and the scheduler's worker is never further behind) has to outlive the worker and the tick.
    /// The caller says of each buffer of the buffer cache that a batch uses it, where (Buffer::
    /// MarkUsage): Go gets a bare handle. Without that a later upload into the same bytes may be
    /// put ahead of the main commands (BufferCacheRuntime::CanReorderUpload), so before this batch.
    /// `may_end_pass`: with a render pass open or a clear waiting all runs are refused otherwise.
    Receipt Go(std::span<const MoveView> views, std::span<const VideoCommon::Move::Run> runs,
               bool may_end_pass);

    std::function<void(MoveCommands&)> spoil; ///< plants a fault (MoveDiag)
    /// The last permit: asked once the pass has ended and the memory is there, right before the batch is recorded. False: nothing of it is made.
    std::function<bool()> permit;

    /// With the reason if the image can take part in nothing.
    [[nodiscard]] VideoCommon::Move::Shape ShapeOf(const Image& image) const;
    [[nodiscard]] VideoCommon::Move::Shape ShapeOf(const MoveView& view) const;

    static constexpr u64 MaxBytes = 256ULL << 20; ///< temporary memory: of a batch, and of the replaced pieces

private:
    /// Memory of its own, which no processor reads: the staging pool's budget is for uploads and downloads, and over it the
    /// pool waits for the chip. One piece does for all batches: they stand in one command stream, each between two barriers over
    /// everything, so one is done with it before the next begins. A larger one replaces it; the old one goes with its tick.
    struct Temporary {
        vk::Buffer buffer;
        u64 size{};
        u64 tick{}; ///< The last batch in it
        u64 wanted{}; ///< ... and the last that needed more than half of it
    };
    /// False: there is no more memory without a wait. Then the batch is refused whole (Refusal::Room).
    [[nodiscard]] bool HaveTemporary(u64 size);
    Temporary temporary;
    std::vector<Temporary> replaced;

    const Device& device;
    Scheduler& scheduler;
    MemoryAllocator& memory_allocator;
    const Settings::ResolutionScalingInfo& resolution;
    VideoCommon::Move::Plan plan;
    std::vector<VideoCommon::Move::Shape> shapes;
    std::vector<MoveCommands::View> targets;
    std::optional<MovePass> pass;
};

} // namespace Vulkan
